"""Step 1: Load & deduplicate MPLADS works, engineer peer features, and find blocked TF-IDF duplicates."""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
if not (RAW_DIR / "mplads-works (1).csv").exists():
    RAW_DIR = ROOT.parent / "mplads-audit-ml" / "data" / "raw"

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STATES = ["Uttar Pradesh", "Gujarat", "Madhya Pradesh", "Maharashtra", "Bihar"]

# Duplicate-search settings
DUP_K = 6                  # neighbours examined per work (self excluded)
DUP_SIM_THRESHOLD = 0.88   # cosine similarity to report a pair
DATE_WINDOW_DAYS = 365     # only compare proposals recommended within +/- this many days
MAX_PAIRS_SAVED = 5000


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())).strip()


def main() -> None:
    print("[1/3] Loading & deduplicating works...")
    w1 = pd.read_csv(RAW_DIR / "mplads-works (1).csv", low_memory=False)
    w3 = pd.read_csv(RAW_DIR / "mplads-works (3).csv", low_memory=False)
    df = pd.concat([w1, w3], ignore_index=True).drop_duplicates(subset=["eSAKSHI work id"], keep="first")
    df = df.drop(columns=["Average rating"], errors="ignore")
    df = df[df["State"].isin(STATES)].copy().reset_index(drop=True)

    # Parse dates & amounts
    for col, out in [("Recommendation date", "rec_date"), ("Sanction date", "sanc_date"), ("Completion date", "comp_date")]:
        df[out] = pd.to_datetime(df[col], errors="coerce")
    for col in ["Recommended amount (INR)", "Sanctioned amount (INR)", "Final amount (INR)", "Paid to vendors (INR)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    rec = df["Recommended amount (INR)"]
    sanc = df["Sanctioned amount (INR)"]
    fin = df["Final amount (INR)"]
    paid = df["Paid to vendors (INR)"]

    df["amount_inr"] = sanc.fillna(rec).fillna(fin).fillna(paid).fillna(0.0).clip(lower=0.0)
    df["log_amount_inr"] = np.log1p(df["amount_inr"])
    # Kept for reference / display; the model uses only log_amount_inr + ratios to avoid weighting money 4x.
    df["log_recommended"] = np.log1p(rec.fillna(0.0).clip(lower=0.0))
    df["log_sanctioned"] = np.log1p(sanc.fillna(rec).fillna(0.0).clip(lower=0.0))
    df["log_final"] = np.log1p(fin.fillna(0.0).clip(lower=0.0))
    df["log_paid"] = np.log1p(paid.fillna(0.0).clip(lower=0.0))

    # Ratios
    df["sanc_to_rec_ratio"] = np.where((rec > 0) & sanc.notna(), (sanc / rec).clip(0, 5), 1.0)
    df["final_to_sanc_ratio"] = np.where((sanc > 0) & fin.notna(), (fin / sanc).clip(0, 5), 1.0)
    df["paid_to_final_ratio"] = np.where((fin > 0) & paid.notna(), (paid / fin).clip(0, 5), 1.0)

    # Lifecycle lags. Raw lags keep NaN when a date is missing; sentinel -1 is no longer used.
    sanction_lag_raw = (df["sanc_date"] - df["rec_date"]).dt.days.clip(lower=0)
    exec_lag_raw = (df["comp_date"] - df["sanc_date"]).dt.days.clip(lower=0)
    is_completed = df["Status"] == "Completed"

    # Structural status/photo mismatches (instant_completion uses the raw lag, before any filling)
    photos_yes = df["Photos on eSAKSHI"].fillna("no").str.lower().str.strip() == "yes"
    df["photo_missing_on_completed"] = (is_completed & (~photos_yes)).astype(int)
    df["paid_without_completion"] = ((~is_completed) & (paid.fillna(0) > 0)).astype(int)
    df["instant_completion"] = (is_completed & exec_lag_raw.notna() & (exec_lag_raw <= 1)).astype(int)

    # Missing-value handling: impute with the median instead of an in-band sentinel.
    df["sanction_lag_days"] = sanction_lag_raw.fillna(sanction_lag_raw.median() if sanction_lag_raw.notna().any() else 0.0)
    df["exec_lag_days"] = np.where(is_completed, exec_lag_raw.fillna(exec_lag_raw.median() if exec_lag_raw.notna().any() else 0.0), 0.0)

    # Delay for OPEN works: days since sanction vs. what completed works of the same type typically take.
    all_dates = pd.concat([df["rec_date"], df["sanc_date"], df["comp_date"]]).dropna()
    ref_date = all_dates.max() if len(all_dates) else pd.Timestamp.today()
    dropped_status = df["Status"].fillna("").str.contains("cancel|drop|reject|withdraw", case=False, regex=True)
    open_mask = (~is_completed) & (~dropped_status) & df["sanc_date"].notna()
    df["days_open"] = ((ref_date - df["sanc_date"]).dt.days).where(open_mask, 0).fillna(0).clip(lower=0)
    done_mask = is_completed & exec_lag_raw.notna()
    work_exec_med = exec_lag_raw[done_mask].groupby(df.loc[done_mask, "Work"]).median()
    global_exec_med = float(exec_lag_raw[done_mask].median()) if done_mask.any() else 180.0
    df["peer_exec_median_days"] = df["Work"].map(work_exec_med).fillna(global_exec_med).clip(lower=30)
    df["days_open_vs_peer"] = (df["days_open"] / df["peer_exec_median_days"]).clip(0, 20)

    print("[2/3] Computing peer-normalized cost & constituency concentration baselines...")
    peer = (
        df[df["amount_inr"] > 0]
        .groupby(["State", "Work"], as_index=False)["amount_inr"]
        .agg(peer_count="count", peer_mean_inr="mean", peer_median_inr="median")
    )
    peer.loc[peer["peer_count"] < 5, ["peer_mean_inr", "peer_median_inr"]] = np.nan
    work_peer = df[df["amount_inr"] > 0].groupby("Work", as_index=False)["amount_inr"].agg(
        w_mean="mean", w_median="median"
    )
    df = df.merge(peer, on=["State", "Work"], how="left").merge(work_peer, on="Work", how="left")
    df["peer_mean_inr"] = df["peer_mean_inr"].fillna(df["w_mean"]).fillna(df["amount_inr"].mean())
    df["peer_median_inr"] = df["peer_median_inr"].fillna(df["w_median"]).fillna(df["amount_inr"].median())
    df["cost_ratio_vs_peer"] = np.where(df["peer_median_inr"] > 0, (df["amount_inr"] / df["peer_median_inr"]).clip(0, 50), 1.0)

    log_mean = df.groupby("Work")["log_amount_inr"].transform("mean")
    log_std = df.groupby("Work")["log_amount_inr"].transform("std").fillna(0.5).clip(lower=0.15)
    df["cost_zscore_vs_peer"] = ((df["log_amount_inr"] - log_mean) / log_std).clip(-6, 10)

    # Simple entity share: MP's share of works in that IDA
    mp_ida = df.groupby(["MP", "Implementing District Authority"])["eSAKSHI work id"].transform("count")
    ida_tot = df.groupby("Implementing District Authority")["eSAKSHI work id"].transform("count")
    df["mp_share_in_ida"] = np.where(ida_tot > 0, mp_ida / ida_tot, 0.0)

    print("[3/3] Finding near-duplicate proposals (TF-IDF cosine, blocked by Category, cross-state, date-windowed)...")
    df["text_norm"] = [clean_text(f"{w} {d}") for w, d in zip(df["Work"], df["Description"].fillna(""))]
    valid = df["text_norm"].str.len() >= 20
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_txt = vec.fit_transform(df.loc[valid, "text_norm"])
    pos_map = {int(idx): p for p, idx in enumerate(df.index[valid])}

    max_sim = np.zeros(len(df))
    nearest_id = np.full(len(df), -1, dtype=int)
    pairs: dict[tuple[int, int], dict] = {}

    block_key = df["Category"].fillna("Other")
    for _, grp in df.loc[valid].groupby(block_key[valid], sort=False):
        if len(grp) < 2:
            continue
        idxs = grp.index.to_numpy()
        X_blk = X_txt[[pos_map[int(i)] for i in idxs]]
        k_eff = min(DUP_K, len(grp))
        dists, nbrs = (
            NearestNeighbors(n_neighbors=k_eff, metric="cosine", algorithm="brute").fit(X_blk).kneighbors(X_blk)
        )
        wids = grp["eSAKSHI work id"].to_numpy()
        mps = grp["MP"].to_numpy()
        states = grp["State"].to_numpy()
        idas = grp["Implementing District Authority"].fillna("").to_numpy()
        works = grp["Work"].to_numpy()
        descs = grp["Description"].fillna("").to_numpy()
        recs = grp["rec_date"].to_numpy()

        for li in range(len(grp)):
            oi = int(idxs[li])
            best_s, best_w = 0.0, -1
            for r in range(k_eff):
                lj = int(nbrs[li, r])
                if lj == li:  # exclude the work itself (ties can push it off rank 0)
                    continue
                # date window: skip proposals recommended far apart in time
                if not (pd.isna(recs[li]) or pd.isna(recs[lj])):
                    if abs((recs[li] - recs[lj]) / np.timedelta64(1, "D")) > DATE_WINDOW_DAYS:
                        continue
                sim = float(max(0.0, 1.0 - dists[li, r]))
                if sim > best_s:
                    best_s, best_w = sim, int(wids[lj])
                if sim >= DUP_SIM_THRESHOLD:
                    a, b = (li, lj) if wids[li] < wids[lj] else (lj, li)
                    key = (int(wids[a]), int(wids[b]))
                    if key in pairs and pairs[key]["cosine_similarity"] >= round(sim, 4):
                        continue
                    gap = np.nan
                    if not (pd.isna(recs[a]) or pd.isna(recs[b])):
                        gap = abs((recs[a] - recs[b]) / np.timedelta64(1, "D"))
                    pairs[key] = {
                        "work_id_a": key[0],
                        "work_id_b": key[1],
                        "cosine_similarity": round(sim, 4),
                        "same_mp": bool(mps[a] == mps[b]),
                        "cross_state": bool(states[a] != states[b]),
                        "same_district_authority": bool(idas[a] == idas[b]),
                        "date_gap_days": gap,
                        "state": str(states[a]),
                        "state_b": str(states[b]),
                        "district_a": str(idas[a]),
                        "district_b": str(idas[b]),
                        "work_type": str(works[a]),
                        "desc_a": str(descs[a]),
                        "desc_b": str(descs[b]),
                    }
            max_sim[oi] = best_s
            nearest_id[oi] = best_w

    df["max_text_sim"] = np.round(max_sim, 4)
    df["nearest_work_id"] = nearest_id
    df = df.drop(columns=["w_mean", "w_median", "peer_count", "rec_date", "sanc_date", "comp_date", "text_norm"])

    dup_df = pd.DataFrame(list(pairs.values()))
    if dup_df.empty:
        dup_df = pd.DataFrame(
            columns=["work_id_a", "work_id_b", "cosine_similarity", "same_mp", "cross_state",
                     "same_district_authority", "date_gap_days", "state", "state_b",
                     "district_a", "district_b", "work_type", "desc_a", "desc_b"]
        )
    else:
        # Prefer pairs across different districts/MPs first: those are the interesting cross-jurisdiction cases.
        dup_df = dup_df.sort_values(
            ["cosine_similarity", "same_district_authority", "same_mp"], ascending=[False, True, True]
        )

    df.to_csv(OUT_DIR / "works_features.csv", index=False)
    dup_df.head(MAX_PAIRS_SAVED).to_csv(OUT_DIR / "duplicate_pairs.csv", index=False)
    print(f"Saved {len(df):,} works -> {OUT_DIR / 'works_features.csv'} and {len(dup_df):,} duplicate pairs.")


if __name__ == "__main__":
    main()
