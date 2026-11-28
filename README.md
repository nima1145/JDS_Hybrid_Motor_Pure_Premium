# Replication Package: Frequency–Severity Hybrid Modeling in Motor Insurance Ratemaking

Official reproducible code, raw numerical outputs, vector figures, and *Journal of Data Science* (`jdsart`) LaTeX submission package for:

> **Where Do Machine Learning Gains Originate in Motor Insurance Ratemaking? Cross-Country Evidence from Frequency–Severity Hybrid Modeling and Symmetric SHAP Actuarial Prior Diagnostics**  
> **Author**: Jiachen Zhang (Guangzhou University, Guangzhou, China)  
> **Contact**: 1378896873@qq.com

This repository is self-contained and path-independent: researchers and referees can export the two public `CASdatasets` benchmarks and reproduce every table (Tables 1–5), statistical test ($B=1{,}000$ Poisson bootstrap and $5\times 5$ repeated stratified CV), and figure (Figures 1–5, vector PDF and 300 DPI PNG) with a single command (`python run_all.py`).

---

## Key Empirical Findings (France `freMTPL2` + Belgium `beMTPL97`, $N = 841{,}203$ Policies)

| Portfolio | Policies ($N$) | Positive Claims | Best Paradigm | Tweedie Dev ($\downarrow$) | Insurance Gini ($\uparrow$) | Portfolio Balance | Decile Slope | $\mathrm{CAR}_{\mathrm{sig}}$ (Freq.) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **France (`freMTPL2`)** | 677,991 | 3.68% | Hybrid B (Pareto optimal) / 2S-LGB (raw dev) | 79.78 / 79.04 | 0.386 / 0.404 | **0.9812** / 0.8746 | **1.1060** / 1.5679 | **100% (5/5)** |
| **Belgium (`beMTPL97`)** | 163,212 | 11.20% | **Hybrid B (LGB-F $\times$ GLM-S)** | **77.59** | **0.252** | **1.0119** | **0.9963** | **100% (3/3)** |

---

## Quick Replication Guide

### Step 1: Environment Setup

Tested on **Python 3.15.2** (compatible with Python 3.10+) and **R 4.6.2** (only needed to export `.rda` files from `CASdatasets`). Locked package versions are recorded in `代码/requirements.txt` and `代码/env_info.txt`.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\python -m pip install -r 代码/requirements.txt
# Linux / macOS:
# .venv/bin/python -m pip install -r 代码/requirements.txt
```

### Step 2: Export Public Benchmark Data (`CASdatasets`)

Export `freMTPL2freq.csv`, `freMTPL2sev.csv`, and `beMTPL97.csv` from [CASdatasets](https://github.com/dutangc/CASdatasets):

```bash
# Option A: Export directly from CRAN / installed CASdatasets R package
Rscript 代码/00_export_casdatasets.R

# Option B: Export from a locally downloaded CASdatasets-master/data folder
Rscript 代码/00_export_casdatasets.R path/to/CASdatasets-master/data
```

### Step 3: One-Command Full Replication (`SEED = 2026`)

```bash
python run_all.py --stage all

# Or execute individual stages:
python run_all.py --stage france      # France freMTPL2 core models & diagnostics
python run_all.py --stage belgium     # Belgium beMTPL97 9-paradigm pipeline
python run_all.py --stage extensions  # French post-calibration/monotonicity + B=1000 unified paired tests
python run_all.py --stage figures     # Regenerate all 5 vector PDF & 300 DPI PNG English figures
```

### Step 4: Compile Official JDS LaTeX Manuscript

Upload `论文编写/投稿与附件/JDS_LaTeX_Overleaf.zip` directly to Overleaf (`pdfLaTeX`), or compile locally:

```bash
cd 论文编写/投稿与附件/JDS_LaTeX
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Repository Structure

```text
.
├─ run_all.py                              # One-command full replication entry point
├─ 代码/
│  ├─ 00_export_casdatasets.R              # Exports freMTPL2freq, freMTPL2sev, beMTPL97 CSVs
│  ├─ france/                              # Self-contained France (freMTPL2) scripts (01–06)
│  ├─ 01_be_prepare.py                     # Belgium (beMTPL97) data card, 8 gates, 5x5 splits
│  ├─ 02_be_freq_sev_models.py             # Belgium frequency (Poisson/QP/NB2) & severity (Gamma/LogNorm)
│  ├─ 03_be_pure_premium_and_monotone.py   # Belgium 9-paradigm CV (incl. monotonicity & post-calibration)
│  ├─ 04_be_shap_and_eval.py               # Belgium symmetric SHAP, bootstrap CI, 5x5 CV
│  ├─ 05_plot_english_figures.py           # Generates 5 vector PDF + 300 DPI PNG figures (Figures 1–5)
│  ├─ 08_fr_extensions.py                  # French post-calibration/monotonicity + B=1000 unified tests
│  ├─ requirements.txt / env_info.txt      # Locked software versions
│  └─ results/                             # All raw CSV/JSON/TXT numerical outputs verifying Tables 1–5
├─ 论文编写/
│  ├─ 图表/                             # 5 vector PDF + 300 DPI PNG English figures
│  └─ 投稿与附件/
│     ├─ JDS_LaTeX/                        # Official JDS review LaTeX source (main.tex, references.bib, jdsart.cls, jds2.bst, vector PDFs)
│     ├─ JDS_LaTeX_Overleaf.zip            # Ready-to-upload Overleaf archive
│
│     └─ Cover_Letter_JDS.md
└─ 论文资料/
   ├─ 01_数据/                             # Place exported CASdatasets CSVs here (git-ignored)
   └─ 参考基线/                         # Pre-computed French baseline CSVs for quick verification
```
