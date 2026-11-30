"""Step 2: Run all Unsupervised Learning syllabus algorithms + Why-Flagged explanations."""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import davies_bouldin_score, pairwise_distances, silhouette_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
SEED = 42

# One money column (not four correlated ones) and no binary rule flags: the status/photo/payout rules live
# only in the explicit "domain" term below, so they are not counted twice.
FEATURES = [
    "log_amount_inr",
    "sanc_to_rec_ratio",
    "final_to_sanc_ratio",
    "paid_to_final_ratio",
    "cost_ratio_vs_peer",
    "cost_zscore_vs_peer",
    "sanction_lag_days",
    "exec_lag_days",
    "days_open_vs_peer",
    "instant_completion",
    "mp_share_in_ida",
    "max_text_sim",
]
DOMAIN_COLS = [
    "cost_ratio_vs_peer",
    "cost_zscore_vs_peer",
    "photo_missing_on_completed",
    "paid_without_completion",
    "max_text_sim",
    "days_open_vs_peer",
]

# Score = weighted blend of: Isolation Forest pct, LOF pct, explicit rules, DBSCAN noise, k-Means centroid distance pct
SCORE_WEIGHTS = (0.35, 0.25, 0.20, 0.10, 0.10)
FLAG_THRESHOLD = 65.0
# Independent rule signals: a work showing this many at once is flagged even if the unsupervised models rank it as ordinary.
MIN_RULE_SIGNALS = 2


def simple_kmedoids(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    D = cdist(X, X, metric="euclidean")
    meds = rng.choice(len(X), size=k, replace=False)
    for _ in range(15):
        labels = D[:, meds].argmin(axis=1)
        new_meds = meds.copy()
        for c in range(k):
            m = np.where(labels == c)[0]
            if len(m) > 0:
                new_meds[c] = m[np.argmin(D[np.ix_(m, m)].sum(axis=1))]
        if np.array_equal(meds, new_meds):
            break
        meds = new_meds
    return X[meds]


def compute_components(frame: pd.DataFrame, db_labels: np.ndarray | None = None) -> dict:
    """Run every detector on `frame` and return the score components (all on a 0-100 scale)."""
    X_raw = frame[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    X = StandardScaler().fit_transform(X_raw)

    ifo = IsolationForest(n_estimators=200, contamination=0.03, random_state=SEED, n_jobs=-1)
    if_flag = (ifo.fit_predict(X) == -1).astype(int)
    if_pct = pd.Series(-ifo.score_samples(X)).rank(pct=True).to_numpy() * 100

    lof = LocalOutlierFactor(n_neighbors=35, contamination=0.03, n_jobs=-1)
    lof_flag = (lof.fit_predict(X) == -1).astype(int)
    lof_pct = pd.Series(-lof.negative_outlier_factor_).rank(pct=True).to_numpy() * 100

    if db_labels is None:
        db_labels = DBSCAN(eps=1.6, min_samples=15, n_jobs=-1).fit_predict(X)
    noise_pct = (db_labels == -1).astype(int) * 100.0

    km = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=SEED).fit(X)
    cen_dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    cen_pct = pd.Series(cen_dist).rank(pct=True).to_numpy() * 100

    domain = (
        np.clip((frame["cost_zscore_vs_peer"].to_numpy() - 1.5) / 4.5, 0, 1) * 30.0
        + frame["photo_missing_on_completed"].to_numpy() * 15.0
        + frame["paid_without_completion"].to_numpy() * 20.0
        + np.clip((frame["max_text_sim"].to_numpy() - 0.85) / 0.15, 0, 1) * 15.0
        + np.clip((frame["days_open_vs_peer"].to_numpy() - 2.0) / 6.0, 0, 1) * 20.0
    )
    rule_count = (
        (frame["cost_ratio_vs_peer"].to_numpy() >= 3.0).astype(int)
        + (frame["photo_missing_on_completed"].to_numpy() == 1).astype(int)
        + (frame["paid_without_completion"].to_numpy() == 1).astype(int)
        + (frame["max_text_sim"].to_numpy() >= 0.88).astype(int)
        + (frame["days_open_vs_peer"].to_numpy() >= 4.0).astype(int)
    )
    return {
        "X": X, "if_flag": if_flag, "lof_flag": lof_flag, "if_pct": if_pct, "lof_pct": lof_pct,
        "db_labels": db_labels, "noise_pct": noise_pct, "cen_pct": cen_pct, "domain": domain, "rule_count": rule_count,
        "km_labels": km.labels_,
    }


def combine_scores(c: dict, w: tuple = SCORE_WEIGHTS) -> np.ndarray:
    blend = np.clip(
        w[0] * c["if_pct"] + w[1] * c["lof_pct"] + w[2] * c["domain"] + w[3] * c["noise_pct"] + w[4] * c["cen_pct"],
        0, 100,
    )
    # Floor: several independent rule signals at once always reach the flag threshold.
    return np.where(c["rule_count"] >= MIN_RULE_SIGNALS, np.maximum(blend, FLAG_THRESHOLD), blend)


def injection_test(df: pd.DataFrame, n_per_type: int = 150) -> dict:
    """Validation without ground truth: inject synthetic anomalies, rerun the full pipeline, measure recall."""
    rng = np.random.default_rng(SEED + 1)
    need = sorted(set(FEATURES + DOMAIN_COLS + ["Status"]))
    base = df[need].reset_index(drop=True)
    n = len(base)
    is_open = (base["Status"] != "Completed").to_numpy()
    pos_amt = (df["amount_inr"].to_numpy() > 0)

    def pick(mask: np.ndarray) -> np.ndarray:
        pool = np.where(mask)[0]
        return rng.choice(pool, size=min(n_per_type, len(pool)), replace=False)

    groups = {}

    # 1) Cost inflation: amount x3-8 versus the real work's peers
    rows = base.iloc[pick(pos_amt)].copy()
    f = rng.uniform(3, 8, size=len(rows))
    rows["log_amount_inr"] = np.log1p(np.expm1(rows["log_amount_inr"]) * f)
    rows["cost_ratio_vs_peer"] = np.minimum(rows["cost_ratio_vs_peer"] * f, 50)
    rows["cost_zscore_vs_peer"] = np.minimum(rows["cost_zscore_vs_peer"] + np.log(f) / 0.8, 10)
    groups["cost_inflation_3x_to_8x"] = rows

    # 2) Stalled project: open 6-15x longer than the typical completion time
    rows = base.iloc[pick(is_open)].copy()
    rows["days_open_vs_peer"] = rng.uniform(6, 15, size=len(rows))
    groups["stalled_open_6x_to_15x"] = rows

    # 3) Payout while not complete + near-duplicate text
    rows = base.iloc[pick(is_open)].copy()
    rows["paid_without_completion"] = 1
    rows["max_text_sim"] = rng.uniform(0.9, 1.0, size=len(rows))
    groups["payout_without_completion_plus_duplicate"] = rows

    injected = pd.concat([g.assign(_group=name) for name, g in groups.items()], ignore_index=True)
    aug = pd.concat([base.assign(_group="real"), injected], ignore_index=True)

    comp = compute_components(aug)
    score = combine_scores(comp)
    flagged = score >= FLAG_THRESHOLD
    ml_flag = (comp["if_flag"] | comp["lof_flag"]).astype(bool)
    grp = aug["_group"].to_numpy()

    out = {
        "n_real": int(n),
        "n_injected": int(len(injected)),
        "threshold": FLAG_THRESHOLD,
        "real_flag_rate_pct": round(float(flagged[grp == "real"].mean() * 100), 2),
        "by_type": [],
    }
    for name in groups:
        m = grp == name
        out["by_type"].append(
            {
                "anomaly_type": name,
                "n": int(m.sum()),
                "recall_full_score_pct": round(float(flagged[m].mean() * 100), 1),
                "recall_models_only_pct": round(float(ml_flag[m].mean() * 100), 1),
            }
        )
    inj = grp != "real"
    out["overall_recall_pct"] = round(float(flagged[inj].mean() * 100), 1)
    return out


def main() -> None:
    df = pd.read_csv(OUT_DIR / "works_features.csv", low_memory=False)
    X_raw = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    X = StandardScaler().fit_transform(X_raw)
    rng = np.random.default_rng(SEED)

    # 1. Scaling & Distance Metrics (Euclidean vs Manhattan vs Cosine)
    print("[1/5] Comparing scaling & distance metrics...")
    s_idx = rng.choice(len(df), size=1000, replace=False)
    raw_amt_mat = df.iloc[s_idx][["amount_inr", "cost_ratio_vs_peer", "sanction_lag_days"]].fillna(0).to_numpy()
    dist_rows = []
    for rep_name, mat in [("Raw Unscaled (INR dominates)", raw_amt_mat), ("Log + StandardScaler", X[s_idx])]:
        for metric in ("euclidean", "manhattan", "cosine"):
            D = pairwise_distances(mat, metric=metric)
            np.fill_diagonal(D, np.inf)
            dist_rows.append(
                {
                    "representation": rep_name,
                    "metric": metric,
                    "median_nearest_neighbor_dist": round(float(np.median(D.min(axis=1))), 4),
                    "p95_nearest_neighbor_dist": round(float(np.percentile(D.min(axis=1), 95)), 4),
                }
            )

    # 2. Partition Clustering: k-Means vs MiniBatch k-Means vs k-Medoids
    print("[2/5] Running k-Means, MiniBatch k-Means, k-Medoids, Agglomerative & DBSCAN...")
    sil_idx = rng.choice(len(df), size=6000, replace=False)
    k_sweep = []
    km5_labels = None
    mb5_labels = None
    for k in range(2, 8):
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED)
        lbl_km = km.fit_predict(X)
        rt_km = time.perf_counter() - t0

        t0 = time.perf_counter()
        mb = MiniBatchKMeans(n_clusters=k, init="k-means++", batch_size=1024, n_init=10, random_state=SEED)
        lbl_mb = mb.fit_predict(X)
        rt_mb = time.perf_counter() - t0

        k_sweep.append(
            {
                "k": k,
                "kmeans_wcss": round(float(km.inertia_), 1),
                "kmeans_silhouette": round(float(silhouette_score(X[sil_idx], lbl_km[sil_idx])), 4),
                "kmeans_davies_bouldin": round(float(davies_bouldin_score(X[sil_idx], lbl_km[sil_idx])), 4),
                "kmeans_sec": round(rt_km, 3),
                "minibatch_silhouette": round(float(silhouette_score(X[sil_idx], lbl_mb[sil_idx])), 4),
                "minibatch_sec": round(rt_mb, 3),
            }
        )
        if k == 5:
            km5_labels, mb5_labels = lbl_km, lbl_mb

    # k-Medoids (fit on 1200 sample, assign all)
    kmed_idx = rng.choice(len(df), size=1200, replace=False)
    medoids = simple_kmedoids(X[kmed_idx], k=5, seed=SEED)
    kmed_labels = cdist(X, medoids, metric="euclidean").argmin(axis=1)

    # Hierarchical Agglomerative (1200 sample) across Ward, Complete, Average
    hier_idx = rng.choice(len(df), size=1200, replace=False)
    hier_rows = []
    for link in ("ward", "complete", "average"):
        lbl_h = AgglomerativeClustering(n_clusters=5, linkage=link).fit_predict(X[hier_idx])
        hier_rows.append(
            {
                "linkage": link,
                "silhouette": round(float(silhouette_score(X[hier_idx], lbl_h)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X[hier_idx], lbl_h)), 4),
            }
        )

    # DBSCAN
    dbs = DBSCAN(eps=1.6, min_samples=15, n_jobs=-1)
    db_labels = dbs.fit_predict(X)
    db_noise = (db_labels == -1)
    valid_db = np.where(~db_noise)[0]
    db_sil = round(float(silhouette_score(X[valid_db[:5000]], db_labels[valid_db[:5000]])), 4) if len(set(db_labels) - {-1}) >= 2 else None

    method_comp = [
        {"method": "k-Means (k=5)", "clusters": 5, "noise_pct": 0.0, "silhouette": k_sweep[3]["kmeans_silhouette"], "db_index": k_sweep[3]["kmeans_davies_bouldin"]},
        {"method": "MiniBatch k-Means (k=5)", "clusters": 5, "noise_pct": 0.0, "silhouette": k_sweep[3]["minibatch_silhouette"], "db_index": round(float(davies_bouldin_score(X[sil_idx], mb5_labels[sil_idx])), 4)},
        {"method": "k-Medoids (k=5, 1.2k fit)", "clusters": 5, "noise_pct": 0.0, "silhouette": round(float(silhouette_score(X[sil_idx], kmed_labels[sil_idx])), 4), "db_index": round(float(davies_bouldin_score(X[sil_idx], kmed_labels[sil_idx])), 4)},
        {"method": "Agglomerative Ward (1.2k)", "clusters": 5, "noise_pct": 0.0, "silhouette": hier_rows[0]["silhouette"], "db_index": hier_rows[0]["davies_bouldin"]},
        {"method": "DBSCAN (eps=1.6, min=15)", "clusters": len(set(db_labels) - {-1}), "noise_pct": round(float(db_noise.mean() * 100), 2), "silhouette": db_sil, "db_index": None},
    ]

    # 3. Anomaly Detection: Isolation Forest + LOF + DBSCAN Noise + Peer Signals
    print("[3/5] Running Isolation Forest, LOF, DBSCAN noise & k-Means centroid distance into one score...")
    comp = compute_components(df, db_labels=db_labels)
    if_flag, lof_flag = comp["if_flag"], comp["lof_flag"]
    score = combine_scores(comp)

    df["cluster_kmeans"] = km5_labels
    df["cluster_dbscan"] = db_labels
    df["iforest_flag"] = if_flag
    df["lof_flag"] = lof_flag
    df["rule_signal_count"] = comp["rule_count"]
    df["anomaly_score"] = np.round(score, 2)
    df["is_flagged"] = (df["anomaly_score"] >= FLAG_THRESHOLD).astype(int)

    # Sensitivity: how arbitrary are the 65 threshold and the weights?
    alt_weights = [(0.25, 0.25, 0.30, 0.10, 0.10), (0.45, 0.20, 0.15, 0.10, 0.10), (0.30, 0.30, 0.20, 0.10, 0.10), (0.35, 0.25, 0.20, 0.20, 0.00)]
    base_set = set(np.where(score >= FLAG_THRESHOLD)[0])
    sensitivity = {
        "flag_counts_by_threshold": {str(t): int((score >= t).sum()) for t in (55, 60, 65, 70, 75)},
        "weight_variants": [],
    }
    for w in alt_weights:
        alt_set = set(np.where(combine_scores(comp, w) >= FLAG_THRESHOLD)[0])
        union = base_set | alt_set
        sensitivity["weight_variants"].append(
            {
                "weights_if_lof_rules_noise_centroid": list(w),
                "flagged": len(alt_set),
                "jaccard_overlap_with_default": round(len(base_set & alt_set) / len(union), 3) if union else 1.0,
            }
        )

    # Validation without ground truth: synthetic anomaly injection
    print("      Running synthetic-anomaly injection test (recall check)...")
    injection = injection_test(df)
    best_k = int(max(k_sweep, key=lambda r: r["kmeans_silhouette"])["k"])

    # 4. Association rules: do model-only outliers (IF or LOF) have a recognisable raw-tag profile?
    # The consequent is MODEL_OUTLIER (IsolationForest or LOF flag). The photo/payout/status tags are NOT model
    # features, so the rules are not just re-deriving the scoring formula.
    print("[4/5] Mining Apriori & FP-Growth rules on raw tags...")
    tx = pd.DataFrame(
        {
            "budget_gt_10L": df["amount_inr"] >= 1_000_000,
            "cost_gt_2x_peer": df["cost_ratio_vs_peer"] >= 2.0,
            "status_completed": df["Status"] == "Completed",
            "status_in_progress": df["Status"] == "Sanctioned, in progress",
            "photo_missing_completed": df["photo_missing_on_completed"] == 1,
            "paid_without_completion": df["paid_without_completion"] == 1,
            "near_duplicate_text": df["max_text_sim"] >= 0.88,
            "open_gt_3x_typical": df["days_open_vs_peer"] >= 3.0,
            "MODEL_OUTLIER": (df["iforest_flag"] == 1) | (df["lof_flag"] == 1),
        }
    )
    rule_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift", "conviction"]
    t0 = time.perf_counter()
    freq_fp = fpgrowth(tx, min_support=0.005, use_colnames=True, max_len=3)
    fp_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    freq_ap = apriori(tx, min_support=0.005, use_colnames=True, max_len=3)
    ap_sec = time.perf_counter() - t0

    try:
        rules = association_rules(freq_fp, metric="confidence", min_threshold=0.12)
        rules = rules[(rules["consequents"] == frozenset({"MODEL_OUTLIER"})) & (rules["lift"] >= 1.5)].copy()
    except (KeyError, ValueError):
        rules = pd.DataFrame()
    if not rules.empty:
        rules["antecedents_str"] = rules["antecedents"].apply(lambda s: " + ".join(sorted(list(s))))
        rules["consequents_str"] = "MODEL_OUTLIER"
        rules["conviction"] = np.where(np.isinf(rules["conviction"]), 99.99, np.round(rules["conviction"], 3))
        rules = rules[rule_cols].sort_values("lift", ascending=False)
    else:
        rules = pd.DataFrame(columns=rule_cols)  # header-only CSV, so the dashboard can still load it

    # Build clean "Why Was This Flagged?" explanation strings
    reasons, algos = [], []
    for r in df.itertuples(index=False):
        a = []
        if r.iforest_flag == 1:
            a.append("Isolation Forest")
        if r.lof_flag == 1:
            a.append("Local Outlier Factor")
        if r.cluster_dbscan == -1:
            a.append("DBSCAN Noise (-1)")
        if r.cost_ratio_vs_peer >= 2.0:
            a.append(f"Peer Baseline ({r.cost_ratio_vs_peer:.1f}x median)")
        if r.max_text_sim >= 0.88:
            a.append(f"TF-IDF Cosine ({r.max_text_sim:.2f})")
        if r.rule_signal_count >= MIN_RULE_SIGNALS:
            a.append(f"{int(r.rule_signal_count)} Rule Signals")
        algos.append(", ".join(a) if a else "Composite Score")

        why = []
        # Uses the same median-based ratio that triggers the 'Peer Baseline' tag, so tag and text always agree.
        if r.cost_ratio_vs_peer >= 2.0:
            why.append(f"Budget Rs.{r.amount_inr:,.0f} is {r.cost_ratio_vs_peer:.2f}x the median for comparable '{r.Work}' works (median Rs.{r.peer_median_inr:,.0f}).")
        if r.days_open_vs_peer >= 3.0:
            why.append(f"Open {r.days_open:,.0f} days since sanction, {r.days_open_vs_peer:.1f}x the typical completion time for this work type.")
        if r.paid_without_completion == 1:
            why.append(f"Vendor payout recorded while work status is '{r.Status}'.")
        if r.photo_missing_on_completed == 1:
            why.append("Marked Completed with no verification photos on eSAKSHI.")
        if r.max_text_sim >= 0.88:
            why.append(f"Near-duplicate description (cosine={r.max_text_sim:.2f}) matching Work ID {r.nearest_work_id}.")
        if not why:
            why.append(f"Multi-feature outlier across budget ratios and lifecycle lags (score {r.anomaly_score:.1f}/100).")
        reasons.append(" | ".join(why))

    df["flagged_by"] = algos
    df["why_flagged"] = reasons

    # 5. Dimensionality Reduction: PCA vs t-SNE (on 2,500-row priority sample)
    print("[5/5] Running PCA vs. t-SNE...")
    pca = PCA(n_components=4, random_state=SEED)
    X_pca = pca.fit_transform(X)
    df["pca_1"] = np.round(X_pca[:, 0], 4)
    df["pca_2"] = np.round(X_pca[:, 1], 4)

    # Mostly a uniform random sample (so the flagged share is representative) plus 200 top-scored extras
    # so the flagged region is visible. `sample_type` records which is which; the app discloses the oversampling.
    rand_idx = rng.choice(len(df), size=2800, replace=False)
    top_all = np.argsort(df["anomaly_score"].to_numpy())[::-1]
    extra_idx = np.setdiff1d(top_all[:600], rand_idx)[:200]
    s_tsne = np.sort(np.concatenate([rand_idx, extra_idx]))
    extra_set = set(extra_idx.tolist())

    proj_df = df.iloc[s_tsne][
        ["eSAKSHI work id", "State", "Category", "Work", "Status", "amount_inr", "anomaly_score", "is_flagged", "cluster_kmeans", "cluster_dbscan", "pca_1", "pca_2"]
    ].copy().reset_index(drop=True)
    proj_df["sample_type"] = ["top_scored_extra" if int(i) in extra_set else "random" for i in s_tsne]

    tsne_metrics = []
    for perp in (15, 30, 50):
        t0 = time.perf_counter()
        emb = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", max_iter=600, random_state=SEED).fit_transform(X[s_tsne])
        proj_df[f"tsne_{perp}_1"] = np.round(emb[:, 0], 4)
        proj_df[f"tsne_{perp}_2"] = np.round(emb[:, 1], 4)
        tsne_metrics.append(
            {
                "perplexity": perp,
                "trustworthiness_k15": round(float(trustworthiness(X[s_tsne], emb, n_neighbors=15)), 4),
                "runtime_sec": round(time.perf_counter() - t0, 2),
            }
        )

    # Save ALL flagged works (no cap) so the dashboard KPI and the table agree.
    flagged = df[df["is_flagged"] == 1].sort_values("anomaly_score", ascending=False)
    flagged.to_csv(OUT_DIR / "flagged_works.csv", index=False)
    proj_df.to_csv(OUT_DIR / "projection_sample.csv", index=False)
    rules.to_csv(OUT_DIR / "association_rules.csv", index=False)

    # Map data: per-district roll-up of flagged works
    district = (
        df.groupby(["State", "Implementing District Authority"], as_index=False)
        .agg(
            works=("eSAKSHI work id", "count"),
            flagged=("is_flagged", "sum"),
            avg_score=("anomaly_score", "mean"),
            total_amount_inr=("amount_inr", "sum"),
            flagged_amount_inr=("amount_inr", lambda s: float(s[df.loc[s.index, "is_flagged"] == 1].sum())),
        )
        .rename(columns={"Implementing District Authority": "district"})
    )
    district["flag_rate_pct"] = np.round(district["flagged"] / district["works"] * 100, 2)
    district["avg_score"] = district["avg_score"].round(2)
    district.to_csv(OUT_DIR / "district_summary.csv", index=False)

    summary = {
        "total_works": int(len(df)),
        "flagged_works": int(df["is_flagged"].sum()),
        "flag_threshold": FLAG_THRESHOLD,
        "score_weights_if_lof_rules_noise_centroid": list(SCORE_WEIGHTS),
        "best_k_by_silhouette": best_k,
        "sensitivity": sensitivity,
        "injection_test": injection,
        "dbscan_noise_pct": round(float(db_noise.mean() * 100), 2),
        "tsne_sample_size": int(len(s_tsne)),
        "distance_metrics": dist_rows,
        "k_sweep": k_sweep,
        "hierarchical_linkages": hier_rows,
        "method_comparison": method_comp,
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_trustworthiness_k15": round(float(trustworthiness(X[s_tsne], X_pca[s_tsne, :2], n_neighbors=15)), 4),
        "tsne_sweep": tsne_metrics,
        "apriori_vs_fpgrowth": {
            "fpgrowth_sec": round(fp_sec, 4),
            "apriori_sec": round(ap_sec, 4),
            "identical_itemsets": len(freq_fp) == len(freq_ap),
            "rules_count": int(len(rules)),
        },
    }
    (OUT_DIR / "syllabus_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Flagged {summary['flagged_works']:,} works out of {summary['total_works']:,}.")


if __name__ == "__main__":
    main()
