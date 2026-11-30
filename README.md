# 🔍 Unsupervised Anomaly Detection & Audit Triage for MPLADS Public Works

![Python](https://img.shields.io/badge/Python-3.14-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly-FF4B4B.svg)
![Course](https://img.shields.io/badge/INT396-Unsupervised%20Machine%20Learning-0F766E.svg)

**Authors:** Ommi Hemanth Yadav (`12412388`) · N S Siddartha (`12418846`)  
**Repository:** [https://github.com/Mikey-i/Anomaly-Detection-and-Audit-Triage](https://github.com/Mikey-i/Anomaly-Detection-and-Audit-Triage)  
📄 **IEEE Research Report:** [IEEE_Research_Report_SIH26102.pdf](IEEE_Research_Report_SIH26102.pdf) — *Unsupervised Anomaly Detection and Audit Triage for Public Works Disbursements Under the MPLAD Scheme*

> **Responsible Framing & Caveat:** Public MPLADS eSAKSHI records contain **no verified fraud ground-truth labels**. Flags denote statistical deviations in public administrative data (cost ratios, lifecycle mismatches, density outliers, and repeated text templates) to prioritize human audit review—never allegations of misconduct against any Member of Parliament, district authority, or vendor.

---

## 🧩 3-Stage Pipeline Architecture

```mermaid
flowchart LR
    A["Raw eSAKSHI CSVs<br/>(mplads-works 1 & 3)"] --> B["Stage 1: 1_prepare_data.py<br/>(Dedup 44,271 Works + 16 Features + Blocked TF-IDF)"]
    B --> C["Stage 2: 2_run_models.py<br/>(Scaling, 5 Clusterers, IF+LOF+DBSCAN, PCA/t-SNE, Rules)"]
    C --> D["outputs/<br/>(flagged_works.csv, projection_sample.csv, rules, metrics)"]
    D --> E["Stage 3: app.py<br/>(4-Tab Click-to-Explain Streamlit Dashboard)"]
```

| Stage / Syllabus Topic | Methodologies Implemented |
| :--- | :--- |
| **16 Engineered Features** (`1_prepare_data.py`) | `log(1+x)` 4-stage budgets, 3 stage ratios (`sanc/rec`, `final/sanc`, `paid/final`), `(State, Work)` peer cost ratio & log z-score, sanction/execution lags, 3 mismatch flags (`photo_missing_on_completed`, `paid_without_completion`, `instant_completion`), `mp_share_in_ida`, and `(State, Category)`-blocked TF-IDF `max_text_sim` |
| **Scaling & Distance Metrics** | Raw unscaled vs. `Log + StandardScaler` across **Euclidean**, **Manhattan**, and **Cosine** (`1,000`-record sample) |
| **Clustering (5 Families)** | **`k-Means (k-means++)`**, **`MiniBatch k-Means`**, **`k-Medoids` (PAM)**, **`Agglomerative`** (`ward`, `complete`, `average`), and **`DBSCAN`** (`eps=1.6`, `min_samples=15`, `-1` noise) |
| **Dimensionality Reduction** | **`PCA`** (4 components) vs. **`t-SNE`** (`perplexity` $\in \{15, 30, 50\}$, $n=2{,}500$ stratified sample, 15-neighbor trustworthiness) |
| **Multi-Signal Anomaly Scoring** | **`Isolation Forest`** (`200` trees) + **`LOF`** (`k=35`) + **`DBSCAN` noise** + domain peer/mismatch signals ($S_i \ge 65.0$) |
| **Non-Circular Association Rules** | **`FP-Growth`** & **`Apriori`** (`min_support=0.005`, `max_len=3`) mined strictly over raw operational tags with `FLAGGED` as consequent |

---

## 📊 Key Findings (Summarized from the Research Report)

- **Multi-State Scope:** Evaluated across `Uttar Pradesh`, `Gujarat`, `Madhya Pradesh`, `Maharashtra`, and `Bihar` (`44,271` deduplicated eSAKSHI works paired with `44,810` vendor disbursement records, with a prioritized 3-state deep-coverage slice across `UP`, `MP`, and `Gujarat`).
- **Triage Enrichment & Case Study:** At $S_i \ge 65.0$, flagged records show **`6.13×` lift in payouts recorded prior to completion** and **`1.08×` median peer-cost lift** (illustrated by Work ID `294027`, where `₹1.45 Cr` vs. `₹8.73 L` peer avg reflects `22` tin bus sheds bundled under one work ID alongside an `₹85.80 L` pre-completion payout).
- **IF vs. LOF Complementarity (`0/100` Overlap):** Isolation Forest and LOF (`k=35`) exhibit **`0/100` overlap** in their respective Top-100 lists (`Jaccard = 0.000`): Isolation Forest surfaces global high-budget/batch extremes, while LOF surfaces locally anomalous mid-budget ratio and lag combinations.
- **Non-Circular Raw-Tag Rules (`FLAGGED` Consequent):** `FP-Growth` and `Apriori` return identical frequent itemsets, led by `paid_without_completion + vendor_conc_high_hhi ==> FLAGGED` (**`lift = 8.132`**, `confidence = 0.3308`, `conviction = 1.434`) and `paid_without_completion ==> FLAGGED` (`lift = 5.074`).
- **Clustering & Projection Trade-Offs:** `k-Means` and `MiniBatch k-Means` yield nearly identical Silhouette/Davies–Bouldin profiles across $k \in \{2,\dots,7\}$; `k-Medoids` resists extreme-budget centroid drift; `Ward` gives the most compact hierarchical clusters; `PCA` exposes discrete status/flag bands while `t-SNE` achieves higher local 15-neighbor trustworthiness.

---

## 📁 Folder Structure

```text
.
├── .streamlit/config.toml            # Clean light teal/slate Streamlit theme
├── data/raw/                         # Place mplads-works (1).csv & mplads-works (3).csv here
├── outputs/                          # Generated CSVs & syllabus_metrics.json for the dashboard
├── 1_prepare_data.py                 # Stage 1: Deduplication, 16 features & blocked TF-IDF pairs
├── 2_run_models.py                   # Stage 2: Scaling, 5 clusterers, IF/LOF, rules & PCA/t-SNE
├── app.py                            # Stage 3: 4-tab Streamlit + Plotly audit workbench
├── IEEE_Research_Report_SIH26102.pdf # 7-page IEEE research report
├── requirements.txt                  # Pinned Python dependencies
└── README.md
```

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Add Data (Optional if `outputs/` is already built)
Place `mplads-works (1).csv` and `mplads-works (3).csv` inside `data/raw/`.

### 3. Run Pipeline & Launch Dashboard
```bash
python 1_prepare_data.py
python 2_run_models.py
streamlit run app.py
```
Open **http://127.0.0.1:8501** in your browser.

---

## 🖥️ 4-Tab Interactive Dashboard (`app.py`)
1. **Flagged Works & Why Flagged:** Prioritized audit queue ($S_i \ge 65.0$), state/sector filters, repeated-work grouping, default MP/entity privacy masking toggle, and **click-any-row** natural-language explanations.
2. **PCA vs. t-SNE:** Side-by-side 2D projections with perplexity selector (`15, 30, 50`), color encoding by flag/cluster, and 15-neighbor trustworthiness.
3. **Clustering & Distances:** Unscaled vs. standardized distance benchmarks (`Euclidean`, `Manhattan`, `Cosine`), 5-method scorecards, and `k`-sweep curves ($k \in \{2,\dots,7\}$).
4. **Association Rules & Duplicates:** Non-circular `FP-Growth`/`Apriori` rules (`support`, `confidence`, `lift`, `conviction`) and blocked TF-IDF near-duplicate pairs ($\ge 0.88$).
