"""Step 3: Polished 4-tab Streamlit + Plotly Dashboard for the Unsupervised ML Syllabus Edition."""

from __future__ import annotations

import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
TOP_3_STATES = ["Uttar Pradesh", "Madhya Pradesh", "Gujarat"]
ALL_5_STATES = ["Uttar Pradesh", "Madhya Pradesh", "Gujarat", "Bihar", "Maharashtra"]

st.set_page_config(
    page_title="MPLADS Anomaly & Audit Triage (Syllabus Edition)",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_data():
    metrics = json.loads((OUT_DIR / "syllabus_metrics.json").read_text(encoding="utf-8"))
    flagged = pd.read_csv(OUT_DIR / "flagged_works.csv", low_memory=False)
    proj = pd.read_csv(OUT_DIR / "projection_sample.csv", low_memory=False)
    rules = pd.read_csv(OUT_DIR / "association_rules.csv", low_memory=False)
    dups = pd.read_csv(OUT_DIR / "duplicate_pairs.csv", low_memory=False)
    # Columns added by the cross-state / date-windowed duplicate search (defaults keep older outputs loadable)
    for col, default in [("cross_state", False), ("same_district_authority", False), ("date_gap_days", np.nan), ("state_b", None)]:
        if col not in dups.columns:
            dups[col] = default
    dups["state_b"] = dups["state_b"].fillna(dups["state"])
    district_path = OUT_DIR / "district_summary.csv"
    district = pd.read_csv(district_path, low_memory=False) if district_path.exists() else pd.DataFrame()
    return metrics, flagged, proj, rules, dups, district


@st.cache_data(show_spinner=False)
def load_centroids():
    """Optional: data/geo/district_centroids.csv with columns state,district,lat,lon enables the map view."""
    path = ROOT / "data" / "geo" / "district_centroids.csv"
    if not path.exists():
        return None
    geo = pd.read_csv(path)
    geo.columns = [c.strip().lower() for c in geo.columns]
    if not {"district", "lat", "lon"}.issubset(geo.columns):
        return None
    geo["_key"] = geo["district"].astype(str).str.strip().str.lower()
    return geo.drop_duplicates("_key")


def fmt_inr(v: float) -> str:
    if pd.isna(v) or v <= 0:
        return "₹0"
    if v >= 1e7:
        return f"₹{v/1e7:.2f} Cr"
    if v >= 1e5:
        return f"₹{v/1e5:.2f} L"
    return f"₹{v:,.0f}"


def clean_str(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).replace("`", "").split())


def resolve_states(opt: str) -> list[str]:
    if opt.startswith("All 3"):
        return TOP_3_STATES
    if opt.startswith("All 5"):
        return ALL_5_STATES
    return [opt]


def main() -> None:
    if not (OUT_DIR / "syllabus_metrics.json").exists():
        st.error("Outputs not found. Run `1_prepare_data.py` and `2_run_models.py` first.")
        st.stop()

    metrics, flagged, proj, rules, dups, district = load_data()
    thr = metrics.get("flag_threshold", 65.0)

    # Custom clean card styling
    st.markdown(
        """
        <style>
        .pill {display:inline-block; background:#E2E8F0; color:#0F172A; padding:3px 10px;
               border-radius:12px; font-size:12.5px; font-weight:600; margin:2px 5px 2px 0;}
        div[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:10px 14px;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("MPLADS Unsupervised Anomaly & Audit Triage")
    st.caption(
        f"Unsupervised ML Syllabus Edition • 5-State eSAKSHI Dataset ({metrics['total_works']:,} Works) • "
        "Scaling & Distances, k-Means/MiniBatch/k-Medoids, Agglomerative & DBSCAN, PCA vs. t-SNE, IF/LOF, TF-IDF & Apriori/FP-Growth"
    )

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Works Analyzed", f"{metrics['total_works']:,}")
    k2.metric(f"Flagged Works (>={thr:.0f})", f"{metrics['flagged_works']:,}", f"{metrics['flagged_works']/metrics['total_works']*100:.1f}% of dataset")
    k3.metric("PCA 2D Variance", f"{sum(metrics['pca_explained_variance'][:2])*100:.1f}%", f"Trust: {metrics['pca_trustworthiness_k15']:.3f}")
    k4.metric("t-SNE Trust (p=30)", f"{metrics['tsne_sweep'][1]['trustworthiness_k15']:.3f}", "Local neighborhood k=15")
    k5.metric("Raw-Tag Rules", f"{metrics['apriori_vs_fpgrowth']['rules_count']}", "Consequent = MODEL_OUTLIER")

    with st.expander("⚖️ Scope, Data Limits & What a Flag Does / Doesn't Mean", expanded=False):
        c_l1, c_l2 = st.columns(2)
        c_l1.markdown(
            "- **No Fraud Ground Truth:** Public MPLADS records contain no verified fraud labels.\n"
            "- **Data Limits:** `Average rating` was 100% empty and dropped; `Final amount`, `Completion date`, and `Paid to vendors` are missing for non-completed cohorts.\n"
            "- **Not Covered:** The public data has no contractor/vendor field, so contractor-level fraud cannot be assessed. Project size (length, quantity) is also absent, so a high cost ratio can simply mean a bigger project."
        )
        c_l2.markdown(
            "- **What a Flag Means:** Statistically unusual budget vs. `(State, Work)` peers, projects open far longer than typical, status-payout/photo mismatches, or near-duplicate descriptions. Two or more of these rule signals together always flag a work.\n"
            "- **Caveat:** Flags prioritize human audit triage—never accusations against any MP, official, or contractor."
        )

    t1, t2, t3, t4, t5, t6 = st.tabs(
        [
            "1. Flagged Works & Why Flagged",
            "2. PCA vs. t-SNE Comparison",
            "3. Clustering & Distance Metrics",
            "4. Association Rules & Duplicates",
            "5. Geography",
            "6. Validation & Sensitivity",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Click-to-Inspect Table + Why Was This Flagged?
    # ------------------------------------------------------------------
    with t1:
        st.info(
            "**Caveat:** Flags reflect unsupervised outlier scores (`Isolation Forest` + `LOF` + `DBSCAN Noise` + `k-Means centroid distance` + `Peer Cost/Delay/Status rules`) "
            "for human audit triage. **Click any row** in the table to update the **Why Was This Flagged?** card below."
        )

        f1, f2, f3, f4, f5 = st.columns([1.4, 1.2, 0.9, 1.0, 1.2])
        st_opt = f1.selectbox("State Focus (Top 3 Coverage)", ["All 3 (UP, MP, Gujarat)", "Uttar Pradesh", "Madhya Pradesh", "Gujarat", "All 5 States"])
        states = resolve_states(st_opt)
        sectors = sorted(flagged["Category"].dropna().unique().tolist())
        sec_opt = f2.selectbox("Filter by Sector", ["All Sectors"] + sectors)
        sort_by = f3.selectbox("Sort By", ["Anomaly Score", "Peer Median Ratio", "Amount (INR)", "Repeat Count"])
        min_sc = f4.slider("Min Score", float(thr), 100.0, float(thr), 1.0)
        search_q = f5.text_input("Search Work ID / Work / Constituency", "")

        c_tog1, c_tog2 = st.columns([1, 2])
        group_rows = c_tog1.checkbox("Group Repeated Identical Patterns", value=True)
        show_mp = c_tog2.checkbox("Show Individual MP Names (masked by default)", value=False)

        view = flagged[(flagged["State"].isin(states)) & (flagged["anomaly_score"] >= min_sc)].copy()
        if sec_opt != "All Sectors":
            view = view[view["Category"] == sec_opt]
        view["Work"] = view["Work"].fillna("").apply(clean_str)
        view["Category"] = view["Category"].fillna("Other").apply(clean_str)
        view["Cohort"] = np.where(show_mp, view["MP"].fillna(""), view["Constituency"].fillna("") + " (" + view["House"].fillna("") + ")")

        if search_q.strip():
            q = search_q.strip().lower()
            view = view[
                view["eSAKSHI work id"].astype(str).str.contains(q, regex=False)
                | view["Work"].str.lower().str.contains(q, na=False, regex=False)
                | view["Constituency"].fillna("").str.lower().str.contains(q, na=False, regex=False)
            ]

        if group_rows and not view.empty:
            grp_cols = ["State", "Constituency", "Category", "Work", "amount_inr", "anomaly_score"]
            cnts = (
                view.groupby(grp_cols, dropna=False, sort=False)
                .agg(repeat_count=("eSAKSHI work id", "count"), sample_ids=("eSAKSHI work id", lambda s: ", ".join(str(int(x)) for x in list(s)[:3])))
                .reset_index()
            )
            view = view.drop_duplicates(subset=grp_cols, keep="first").merge(cnts, on=grp_cols, how="left")
        else:
            view["repeat_count"] = 1
            view["sample_ids"] = view["eSAKSHI work id"].astype(str)

        sort_map = {
            "Anomaly Score": "anomaly_score",
            "Peer Median Ratio": "cost_ratio_vs_peer",
            "Amount (INR)": "amount_inr",
            "Repeat Count": "repeat_count",
        }
        view = view.sort_values(sort_map[sort_by], ascending=False).reset_index(drop=True)

        if not view.empty:
            with st.expander("📊 Flagged Works Breakdown by Sector", expanded=False):
                sec_df = view.groupby("Category", as_index=False).agg(count=("eSAKSHI work id", "count"), avg_score=("anomaly_score", "mean")).sort_values("count")
                st.plotly_chart(
                    px.bar(sec_df, x="count", y="Category", orientation="h", color="avg_score", text_auto=True, title="Flagged Patterns by Sector", color_continuous_scale="Tealgrn"),
                    use_container_width=True,
                )

        st.markdown(f"**Showing {len(view)} {'distinct patterns' if group_rows else 'works'}** (sorted by `{sort_by}`):")
        disp_cols = ["eSAKSHI work id", "repeat_count", "State", "Cohort", "Category", "Work", "Status", "amount_inr", "peer_mean_inr", "cost_ratio_vs_peer", "anomaly_score"]
        rename_cols = {
            "eSAKSHI work id": "Work ID",
            "repeat_count": "Repeat",
            "Category": "Sector",
            "Work": "Work Type",
            "amount_inr": "Amount (INR)",
            "peer_mean_inr": "Peer Avg (INR)",
            "cost_ratio_vs_peer": "Median Ratio",
            "anomaly_score": "Anomaly Score",
        }
        event = st.dataframe(
            view[disp_cols].head(250).rename(columns=rename_cols),
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Work Type": st.column_config.TextColumn("Work Type", width="large"),
                "Amount (INR)": st.column_config.NumberColumn("Amount (INR)", format="₹%,.0f"),
                "Peer Avg (INR)": st.column_config.NumberColumn("Peer Avg (INR)", format="₹%,.0f"),
                "Median Ratio": st.column_config.NumberColumn("Median Ratio", format="%.2fx"),
                "Anomaly Score": st.column_config.NumberColumn("Anomaly Score", format="%.2f"),
            },
        )

        if not view.empty:
            sel = event.selection.rows[0] if event and event.selection.rows else 0
            row = view.iloc[min(sel, len(view) - 1)]
            obs = float(row["amount_inr"])
            p_avg = float(row["peer_mean_inr"])
            p_med = float(row["peer_median_inr"])
            mult_avg = obs / p_avg if p_avg > 0 else 1.0
            pct_avg = (mult_avg - 1.0) * 100.0

            with st.container(border=True):
                st.markdown(f"### 🔎 Why Was Work ID {int(row['eSAKSHI work id'])} Flagged?")
                st.markdown(
                    f"**Sector:** {row['Category']} • **Work Type:** {row['Work']} • "
                    f"**Location:** {row['Cohort']}, {row['State']} • **Status:** {row['Status']}"
                )
                if int(row["repeat_count"]) > 1:
                    st.info(f"**Repeated Batch:** Represents **{int(row['repeat_count'])} identical works** (sample IDs: {row['sample_ids']}).")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Observed Amount", fmt_inr(obs))
                m2.metric("Peer Comparable Avg", fmt_inr(p_avg), delta=f"Median: {fmt_inr(p_med)}", delta_color="off")
                m3.metric("Vs. Peer Average", f"{mult_avg:.2f}x avg", delta=f"{pct_avg:+.1f}%", delta_color="inverse")
                m4.metric("Vs. Peer Median & Score", f"{row['cost_ratio_vs_peer']:.2f}x median", delta=f"Anomaly Score: {row['anomaly_score']:.1f}/100", delta_color="off")

                pills = "".join(
                    f"<span class='pill'>{html.escape(a.strip())}</span>"
                    for a in str(row["flagged_by"]).split(",") if a.strip()
                )
                st.markdown(f"**Detecting Algorithms:**<br>{pills}", unsafe_allow_html=True)

                st.markdown("**Why This Deserves Audit Investigation:**")
                for part in str(row["why_flagged"]).split(" | "):
                    st.markdown(f"- {clean_str(part)}")
                st.caption(f"Description: {clean_str(row['Description'])}")

    # ------------------------------------------------------------------
    # TAB 2: PCA vs. t-SNE Comparison
    # ------------------------------------------------------------------
    with t2:
        st.info(
            f"**Takeaway:** `t-SNE` (perplexity=30) preserves local neighborhoods (`Trustworthiness = {metrics['tsne_sweep'][1]['trustworthiness_k15']:.3f}`) "
            f"far better than linear `PCA` (`Trustworthiness = {metrics['pca_trustworthiness_k15']:.3f}`, 2D variance `{sum(metrics['pca_explained_variance'][:2])*100:.1f}%`). "
            "Any parallel banding in PCA reflects discrete or clipped features (e.g. `instant_completion`, ratios clipped at their bounds), not real structure."
        )

        if "sample_type" not in proj.columns:
            proj["sample_type"] = "random"
        n_rand = int((proj["sample_type"] == "random").sum())
        rand_flag_pct = proj.loc[proj["sample_type"] == "random", "is_flagged"].mean() * 100 if n_rand else 0.0
        st.caption(
            f"Sample: {len(proj):,} works = {n_rand:,} uniform-random + {len(proj) - n_rand:,} top-scored extras added for visibility. "
            f"Flagged points are therefore over-represented here; the true flagged share is {metrics['flagged_works']/metrics['total_works']*100:.1f}% "
            f"(≈{rand_flag_pct:.1f}% in the random part)."
        )

        proj["Flagged Status"] = np.where(proj["is_flagged"] == 1, f"Flagged (>={thr:.0f})", f"Normal (<{thr:.0f})")
        proj["Cluster"] = "Cluster " + proj["cluster_kmeans"].astype(str)
        proj["DBSCAN"] = np.where(proj["cluster_dbscan"] == -1, "Noise (-1)", "Core Cluster")

        p1, p2 = st.columns(2)
        perp = p1.selectbox("t-SNE Perplexity", [15, 30, 50], index=1)
        color_by = p2.selectbox("Color Projections By", ["Flagged Status", "anomaly_score", "Cluster", "DBSCAN", "State", "Category"], index=0)

        color_map = {f"Flagged (>={thr:.0f})": "#DC2626", f"Normal (<{thr:.0f})": "#94A3B8"}
        hover = ["eSAKSHI work id", "State", "Category", "Work", "anomaly_score"]
        flg_pts = proj[proj["is_flagged"] == 1]

        col_l, col_r = st.columns(2)
        with col_l:
            fig_p = px.scatter(
                proj, x="pca_1", y="pca_2", color=color_by,
                color_discrete_map=color_map if color_by == "Flagged Status" else None,
                color_continuous_scale="YlOrRd" if color_by == "anomaly_score" else None,
                hover_data=hover,
                title=f"PCA (2D Linear • {sum(metrics['pca_explained_variance'][:2])*100:.1f}% Var • Trust={metrics['pca_trustworthiness_k15']:.3f})",
                opacity=0.72,
            )
            fig_p.add_trace(go.Scattergl(x=flg_pts["pca_1"], y=flg_pts["pca_2"], mode="markers", name="Flagged Ring", marker=dict(size=9, color="rgba(0,0,0,0)", line=dict(width=1.4, color="#111827")), hoverinfo="skip"))
            fig_p.update_layout(height=460)
            st.plotly_chart(fig_p, use_container_width=True)
            st.caption("**What this shows (PCA):** Preserves global linear variance; any banding comes from discrete or clipped features.")

        with col_r:
            tw = next(r["trustworthiness_k15"] for r in metrics["tsne_sweep"] if r["perplexity"] == perp)
            tx_c, ty_c = f"tsne_{perp}_1", f"tsne_{perp}_2"
            fig_t = px.scatter(
                proj, x=tx_c, y=ty_c, color=color_by,
                color_discrete_map=color_map if color_by == "Flagged Status" else None,
                color_continuous_scale="YlOrRd" if color_by == "anomaly_score" else None,
                hover_data=hover,
                title=f"t-SNE (Perplexity={perp} • n={len(proj):,} • Trust={tw:.3f})",
                opacity=0.72,
            )
            fig_t.add_trace(go.Scattergl(x=flg_pts[tx_c], y=flg_pts[ty_c], mode="markers", name="Flagged Ring", marker=dict(size=9, color="rgba(0,0,0,0)", line=dict(width=1.4, color="#111827")), hoverinfo="skip"))
            fig_t.update_layout(height=460)
            st.plotly_chart(fig_t, use_container_width=True)
            st.caption("**What this shows (t-SNE):** Preserves local neighbors only; gap widths & blob sizes do NOT measure global distances.")

        b1, b2 = st.columns(2)
        ev = pd.DataFrame({"Component": [f"PC{i+1}" for i in range(len(metrics["pca_explained_variance"]))], "Variance": metrics["pca_explained_variance"]})
        ev["Cumulative"] = ev["Variance"].cumsum()
        fig_ev = px.bar(ev, x="Component", y="Variance", title="PCA Scree & Cumulative Explained Variance")
        fig_ev.add_scatter(x=ev["Component"], y=ev["Cumulative"], mode="lines+markers", name="Cumulative")
        b1.plotly_chart(fig_ev, use_container_width=True)
        b2.markdown(f"**t-SNE Perplexity Sweep (n={len(proj):,} sample)**")
        b2.dataframe(pd.DataFrame(metrics["tsne_sweep"]), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: Clustering & Distance Metrics
    # ------------------------------------------------------------------
    with t3:
        dm = pd.DataFrame(metrics["distance_metrics"])
        eu = dm[dm["metric"] == "euclidean"].set_index("representation")["p95_nearest_neighbor_dist"]
        raw_p95 = float(eu[eu.index.str.startswith("Raw")].iloc[0])
        scaled_p95 = float(eu[~eu.index.str.startswith("Raw")].iloc[0])
        k5 = next((r for r in metrics["k_sweep"] if r["k"] == 5), metrics["k_sweep"][0])
        best_k = metrics.get("best_k_by_silhouette", 5)
        st.info(
            f"**Takeaway:** Log+`StandardScaler` stops raw INR values from dominating distances (p95 nearest-neighbour Euclidean distance `{raw_p95:,.2f}` raw vs. `{scaled_p95:,.2f}` scaled; the scales differ, the point is that raw distance is almost entirely rupees). "
            f"`k-Means` (k=5) reaches Silhouette `{k5['kmeans_silhouette']:.3f}`, which is weak cluster structure. The silhouette-best k in the sweep is `{best_k}`; k=5 is fixed for the method comparison. "
            f"`DBSCAN` labels `{metrics.get('dbscan_noise_pct', float('nan')):.2f}%` of works as `-1` noise. "
            "Clustering feeds the score through DBSCAN noise and distance-to-k-Means-centroid; the other clusterings are shown for comparison only."
        )
        st.subheader("1. Scaling & Distance Metrics (Euclidean vs. Manhattan vs. Cosine)")
        st.dataframe(pd.DataFrame(metrics["distance_metrics"]), use_container_width=True, hide_index=True)

        c_m1, c_m2 = st.columns([1.4, 1.0])
        with c_m1:
            st.subheader("2. Clustering Method Comparison")
            st.dataframe(pd.DataFrame(metrics["method_comparison"]), use_container_width=True, hide_index=True)
        with c_m2:
            st.subheader("Hierarchical Linkages (1.2k sample)")
            st.dataframe(pd.DataFrame(metrics["hierarchical_linkages"]), use_container_width=True, hide_index=True)

        ks = pd.DataFrame(metrics["k_sweep"])
        c_a, c_b = st.columns(2)
        c_a.plotly_chart(px.line(ks, x="k", y="kmeans_wcss", markers=True, title="WCSS / Inertia Curve (Elbow Method Pitfall: Always Decreases)"), use_container_width=True)
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=ks["k"], y=ks["kmeans_silhouette"], mode="lines+markers", name="Silhouette (higher=better)"))
        fig_s.add_trace(go.Scatter(x=ks["k"], y=ks["kmeans_davies_bouldin"], mode="lines+markers", name="Davies-Bouldin (lower=better)"))
        fig_s.update_layout(title="Cluster Validation: Silhouette vs. Davies-Bouldin", xaxis_title="k")
        c_b.plotly_chart(fig_s, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Association Rules & Near-Duplicate Proposals
    # ------------------------------------------------------------------
    with t4:
        ap_fp = metrics["apriori_vs_fpgrowth"]
        st.info(
            f"**Takeaway:** `Apriori` (`{ap_fp['apriori_sec']}s`) and `FP-Growth` (`{ap_fp['fpgrowth_sec']}s`) produce "
            f"{'identical' if ap_fp.get('identical_itemsets') else 'different'} itemsets. Duplicate search is blocked by `Category` (so it crosses state and district lines), "
            "restricted to a ±365-day recommendation window, and excludes each work's own record."
        )

        st.subheader("1. Association Rules (`Raw Tags ==> MODEL_OUTLIER`)")
        st.caption(
            "`MODEL_OUTLIER` = flagged by Isolation Forest or LOF. Photo, payout and status tags are not model inputs, "
            "so these rules describe what model-flagged works look like rather than re-deriving the scoring formula."
        )
        r_left, r_right = st.columns([1.2, 1.0])
        with r_left:
            if rules.empty:
                st.info("No rules passed the support/confidence/lift thresholds on this run.")
            else:
                st.dataframe(rules, use_container_width=True, hide_index=True)
        with r_right:
            if not rules.empty:
                st.plotly_chart(
                    px.scatter(rules, x="support", y="confidence", size="lift", color="lift", hover_data=["antecedents_str", "conviction"], title="Rule Support vs. Confidence (Size/Color = Lift)"),
                    use_container_width=True,
                )

        st.subheader("2. Near-Duplicate Proposals (TF-IDF cosine, cross-district / cross-state)")
        d1, d2, d3 = st.columns(3)
        dup_st = d1.selectbox("State Focus", ["All 3 (UP, MP, Gujarat)", "Uttar Pradesh", "Madhya Pradesh", "Gujarat", "All 5 States"], key="dup_st")
        min_sim = d2.slider("Min Cosine Similarity", 0.88, 1.0, 0.92, 0.01)
        scope = d3.selectbox("Match Scope", ["All", "Same MP Only", "Cross-MP Only", "Different District Only", "Cross-State Only"])

        sel_states = resolve_states(dup_st)
        df_dups = dups[(dups["state"].isin(sel_states) | dups["state_b"].isin(sel_states)) & (dups["cosine_similarity"] >= min_sim)]
        if scope == "Same MP Only":
            df_dups = df_dups[df_dups["same_mp"] == True]
        elif scope == "Cross-MP Only":
            df_dups = df_dups[df_dups["same_mp"] == False]
        elif scope == "Different District Only":
            df_dups = df_dups[df_dups["same_district_authority"] == False]
        elif scope == "Cross-State Only":
            df_dups = df_dups[df_dups["cross_state"] == True]
        st.caption(
            "True district adjacency needs boundary data, which the public CSV does not include. "
            "'Different District' is the proxy: the two works have different Implementing District Authorities."
        )

        st.caption(f"Showing {len(df_dups)} candidate near-duplicate pairs:")
        st.dataframe(
            df_dups.head(120),
            use_container_width=True,
            hide_index=True,
            column_config={"work_type": st.column_config.TextColumn("Work Type", width="large")},
        )


    # ------------------------------------------------------------------
    # TAB 5: Geography (district roll-up; map if centroids supplied)
    # ------------------------------------------------------------------
    with t5:
        st.info(
            "**Takeaway:** Flag rates rolled up by Implementing District Authority. "
            "A map needs coordinates: put a `state,district,lat,lon` CSV at `data/geo/district_centroids.csv` and districts are plotted automatically. "
            "Without it, this tab shows a treemap and ranked table."
        )
        if district.empty:
            st.warning("`outputs/district_summary.csv` not found. Re-run `2_run_models.py`.")
        else:
            g1, g2 = st.columns(2)
            g_states = resolve_states(g1.selectbox("State Focus", ["All 5 States", "All 3 (UP, MP, Gujarat)", "Uttar Pradesh", "Madhya Pradesh", "Gujarat", "Bihar", "Maharashtra"], key="geo_st"))
            min_works = g2.slider("Min works per district", 1, 200, 30, 1, help="Small districts give noisy flag rates.")
            gd = district[district["State"].isin(g_states) & (district["works"] >= min_works)].copy()
            if gd.empty:
                st.info("No districts match these filters.")
            else:
                geo = load_centroids()
                if geo is not None:
                    gd["_key"] = gd["district"].astype(str).str.strip().str.lower()
                    mp = gd.merge(geo[["_key", "lat", "lon"]], on="_key", how="inner")
                    st.caption(f"Mapped {len(mp)} of {len(gd)} districts (unmatched names are omitted from the map but remain in the table).")
                    if not mp.empty:
                        scatter_map = getattr(px, "scatter_map", None) or px.scatter_mapbox
                        kwargs = {"map_style": "open-street-map"} if hasattr(px, "scatter_map") else {"mapbox_style": "open-street-map"}
                        fig_m = scatter_map(
                            mp, lat="lat", lon="lon", size="flagged", color="flag_rate_pct",
                            hover_name="district", hover_data=["State", "works", "flagged", "flag_rate_pct"],
                            color_continuous_scale="YlOrRd", size_max=28, zoom=4, height=520, **kwargs,
                        )
                        st.plotly_chart(fig_m, use_container_width=True)
                fig_tm = px.treemap(
                    gd, path=["State", "district"], values="works", color="flag_rate_pct",
                    color_continuous_scale="YlOrRd", title="Districts sized by works, coloured by flag rate (%)",
                )
                fig_tm.update_layout(height=520)
                st.plotly_chart(fig_tm, use_container_width=True)
                show = gd.sort_values("flag_rate_pct", ascending=False).head(50).copy()
                show["total_amount_inr"] = show["total_amount_inr"].apply(fmt_inr)
                show["flagged_amount_inr"] = show["flagged_amount_inr"].apply(fmt_inr)
                st.markdown("**Top 50 districts by flag rate**")
                st.dataframe(show, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 6: Validation & Sensitivity
    # ------------------------------------------------------------------
    with t6:
        inj = metrics.get("injection_test")
        sens = metrics.get("sensitivity")
        st.info(
            "**Takeaway:** There are no fraud labels, so two substitutes are used: (1) synthetic anomalies are injected into the data and the whole pipeline is re-run to measure recall, "
            "and (2) the score is re-computed under different thresholds and weights to show how much the flagged set depends on those arbitrary choices."
        )
        st.subheader("1. Synthetic-anomaly injection test")
        if inj:
            v1, v2, v3 = st.columns(3)
            v1.metric("Overall recall (full score)", f"{inj['overall_recall_pct']:.1f}%")
            v2.metric("Real works flagged", f"{inj['real_flag_rate_pct']:.2f}%", "false-positive-style baseline", delta_color="off")
            v3.metric("Injected / real rows", f"{inj['n_injected']:,} / {inj['n_real']:,}")
            st.dataframe(pd.DataFrame(inj["by_type"]), use_container_width=True, hide_index=True)
            st.caption(
                "`recall_models_only_pct` counts a work as caught if Isolation Forest or LOF flagged it, ignoring the rules. "
                "Any work with two or more independent rule signals (cost >=3x median, missing photo, payout without completion, near-duplicate text, open >=4x typical) is flagged regardless of the models, "
                "so the payout+duplicate type is caught by construction; cost inflation and stalled projects depend on the models. "
                "Synthetic anomalies are a sanity check on sensitivity, not evidence about real fraud."
            )
        else:
            st.warning("No injection results found. Re-run `2_run_models.py`.")

        st.subheader("2. Threshold and weight sensitivity")
        if sens:
            cnt = pd.DataFrame(
                [{"threshold": float(k), "flagged_works": v} for k, v in sens["flag_counts_by_threshold"].items()]
            )
            c1, c2 = st.columns(2)
            c1.markdown("**Flagged works by score threshold**")
            c1.dataframe(cnt, use_container_width=True, hide_index=True)
            wv = pd.DataFrame(sens["weight_variants"])
            wv["weights_if_lof_rules_noise_centroid"] = wv["weights_if_lof_rules_noise_centroid"].apply(lambda w: " / ".join(f"{x:.2f}" for x in w))
            c2.markdown("**Alternative weights vs. default** (Jaccard = overlap of flagged sets)")
            c2.dataframe(wv, use_container_width=True, hide_index=True)
            st.caption(
                f"Default weights (IF / LOF / rules / DBSCAN noise / k-Means centroid): "
                f"{' / '.join(f'{x:.2f}' for x in metrics.get('score_weights_if_lof_rules_noise_centroid', []))}. "
                "Isolation Forest and LOF contribute percentile ranks, so the score always has a similar spread; treat the threshold as a triage cut, not a probability."
            )
        else:
            st.warning("No sensitivity results found. Re-run `2_run_models.py`.")


if __name__ == "__main__":
    main()

    