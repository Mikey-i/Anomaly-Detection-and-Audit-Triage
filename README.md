# 🔍 MPLADS Unsupervised Anomaly & Audit Triage (Syllabus Edition)

![Python](https://img.shields.io/badge/Python-3.14-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly-FF4B4B.svg)
![Scope](https://img.shields.io/badge/Edition-3--Script%20Syllabus%20Pipeline-0F766E.svg)

A clean, lightweight **3-script + dashboard** implementation of **SIH26102: AI-Powered Anomaly & Audit Triage for MPLADS**, built strictly around core **Unsupervised Machine Learning syllabus** methods—easy to read, present, and run on any laptop.

> **Honest Unsupervised Framing:** Public MPLADS eSAKSHI records contain **no verified fraud ground-truth labels**. Flagged records represent **statistical outliers, peer-relative cost/timing deviations, and near-duplicate text patterns** for human audit review—never automated accusations.

📄 **IEEE Report PDF:** [IEEE_Research_Report_SIH26102.pdf](IEEE_Research_Report_SIH26102.pdf)

---

## 🧩 Syllabus Coverage & Pipeline Flow

```mermaid
flowchart LR
    A["Raw eSAKSHI CSVs<br/>(mplads-works 1 & 3)"] --> B["1_prepare_data.py<br/>(Dedup 44,271 Works + 16 Features + Blocked TF-IDF)"]
    B --> C["2_run_models.py<br/>(Scaling, 5 Clustering Methods, PCA/t-SNE, IF/LOF, Rules)"]
    C --> D["outputs/<br/>(flagged_works.csv, projection_sample.csv, rules, metrics)"]
    D --> E["app.py<br/>(4-Tab Click-to-Explain Streamlit Dashboard)"]
```

| Syllabus Topic | Implementation in `2_run_models.py` / `1_prepare_data.py` |
| :--- | :--- |
| **Scaling & Distance Metrics** | Raw Unscaled vs. `Log + StandardScaler` across **Euclidean**, **Manhattan**, and **Cosine** |
| **Partition Clustering** | **`k-Means (k-means++)`**, **`MiniBatch k-Means`**, and **`k-Medoids` (PAM)** across $k = 2..7$ (WCSS, Silhouette, Davies–Bouldin) |
| **Hierarchical & Density** | **`AgglomerativeClustering`** (`ward`, `complete`, `average`) and **`DBSCAN`** (`eps=1.6`, `min_samples=15`, `-1` noise) |
| **Dimensionality Reduction** | **`PCA`** (4 components, explained variance & scree) vs. **`t-SNE`** (perplexity `15, 30, 50` on $n=2{,}500$ sample, Trustworthiness $k=15$) |
| **Anomaly Detection** | **`IsolationForest`** + **`LocalOutlierFactor`** + **`DBSCAN` noise** + peer/status signals (`>= 65.0` composite score) |
| **Text Similarity** | **`(State, Category)`-blocked TF-IDF + cosine `NearestNeighbors`** (avoids $O(N^2)$ blowup) |
| **Association Rules** | Non-circular **`Apriori`** & **`FP-Growth`** over raw observable tags with `FLAGGED` as the consequent |

---

## 📊 Key Observed Results (`44,271` Works, 5 States)

- **Dataset Slice:** Deduplicated `mplads-works (1).csv` + `mplads-works (3).csv` filtered to `Uttar Pradesh`, `Gujarat`, `Madhya Pradesh`, `Maharashtra`, and `Bihar` (`44,271` works; UI defaults to the top-3 highest-coverage states `UP, MP, Gujarat`).
- **Scaling Impact:** Raw unscaled p95 nearest-neighbor Euclidean distance (`4,371.36`) is dominated by INR magnitude, dropping to `1.68` after `Log + StandardScaler`.
- **Clustering Comparison ($k = 5$):**
  | Method | Clusters | Noise % | Silhouette ↑ | Davies–Bouldin ↓ |
  | :--- | :---: | :---: | :---: | :---: |
  | `k-Means (k=5)` | 5 | 0.0% | **0.2779** | **1.1047** |
  | `MiniBatch k-Means (k=5)` | 5 | 0.0% | 0.2565 | 1.3991 |
  | `k-Medoids (k=5, 1.2k fit)` | 5 | 0.0% | 0.2186 | 1.5482 |
  | `Agglomerative Ward (1.2k)` | 5 | 0.0% | 0.2607 | 1.2884 |
  | `DBSCAN (eps=1.6, min=15)` | 13 | **1.65%** | 0.2464 | — |
- **PCA vs. t-SNE:** Linear `PCA` captures `42.4%` variance in 2D (`Trustworthiness = 0.8811`), whereas `t-SNE` preserves local neighborhoods at **`0.9930`** (`perplexity = 30`).
- **Flagged Works & Rules:** Flagged **`2,268` works** (`>= 65`, top `1,500` exported with `"Why Was This Flagged?"` explanations), surfaced `28,781` near-duplicate pairs ($\cos \ge 0.88$, top `2,000` exported), and extracted **`15` non-circular raw-tag rules** with identical itemsets for `Apriori` (`0.011s`) and `FP-Growth` (`0.130s`).

---

## 📁 Project Structure

```text
mplads-syllabus-simple/
├── .streamlit/config.toml            # Clean light teal/slate dashboard theme
├── data/raw/                         # Place mplads-works (1).csv & mplads-works (3).csv here
├── outputs/                          # Generated CSVs & syllabus_metrics.json for the dashboard
├── 1_prepare_data.py                 # Step 1: Deduplication, peer features & blocked TF-IDF duplicates
├── 2_run_models.py                   # Step 2: All syllabus algorithms & "Why Was This Flagged?" text
├── app.py                            # Step 3: 4-tab interactive Streamlit + Plotly dashboard
├── IEEE_Research_Report_SIH26102.pdf # Two-column IEEE project report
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
Place `mplads-works (1).csv` and `mplads-works (3).csv` inside `data/raw/` (note: `1_prepare_data.py` also checks `../mplads-audit-ml/data/raw/` automatically).

### 3. Run the Pipeline & Launch the Dashboard
```bash
python 1_prepare_data.py
python 2_run_models.py
streamlit run app.py
```
Open **http://127.0.0.1:8501** in your browser.

*(On Windows if `python` / `streamlit` are not on `PATH`, run via `C:\Users\<USER>\AppData\Local\Python\bin\python.exe -m streamlit run app.py`.)*

---

## 🖥️ Dashboard Tabs (`app.py`)
1. **Flagged Works & Why Flagged:** 3-state dropdown (`UP, MP, Gujarat` default), Sector filter, Sort By, repeated-pattern grouping, privacy-masked MP cohorts by default, and **click-any-row** updates to the `"Why Was This Flagged?"` panel (`Observed Amount`, `Peer Avg` & `Median`, `Cost Ratio`, detecting algorithm pills, and bulleted reasons).
2. **PCA vs. t-SNE Comparison:** Side-by-side scatter plots with ringed flagged points, perplexity switcher (`15 / 30 / 50`), scree plot, and `"What this shows"` interpretation notes.
3. **Clustering & Distance Metrics:** Scaling sensitivity table, 5-method clustering scorecard, hierarchical linkages (`ward`, `complete`, `average`), and `WCSS` / `Silhouette` / `Davies–Bouldin` curves.
4. **Association Rules & Duplicates:** Raw-tag `Apriori`/`FP-Growth` rules (`Support vs. Confidence vs. Lift`) and filterable blocked TF-IDF near-duplicate proposal pairs.
