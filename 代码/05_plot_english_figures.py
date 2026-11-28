# -*- coding: utf-8 -*-
"""
05_plot_english_figures.py：为英文期刊版（JDS）生成 5 张全英文 300 DPI 出版级图件
全部输出至 期刊版/论文编写/图表/en_fig*.png，不修改原课程目录。
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
})

ROOT = Path(__file__).parent.parent          # 期刊版/
BE_RES = ROOT / "代码" / "results"
FR_REF = ROOT / "论文资料" / "参考基线"
FR_RAW = ROOT / "代码" / "results" / "fr"    # Self-contained France outputs (run france stage first)
FIG_DIR = ROOT / "论文编写" / "图表"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2026
RNG = np.random.default_rng(SEED)

print("=" * 72)
print("05_plot_english_figures.py: Generating 5 English 300 DPI journal figures")
print("=" * 72)

# ── Load France & Belgium cleaned datasets ───────────────────────────────────
fr_freq = pd.read_csv(FR_RAW / "freq_clean.csv")
fr_sev = pd.read_csv(FR_RAW / "sev_clean.csv")
be_df = pd.read_csv(BE_RES / "be_clean.csv")

# ── Figure 1: Cross-Country EDA (2x3 panels) ─────────────────────────────────
print("[1/5] Generating en_fig01_cross_country_eda.png ...")
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
fig.suptitle("Exploratory Distributions of French (freMTPL2) and Belgian (beMTPL97) MTPL Portfolios",
             fontsize=12.5, fontweight="bold")

# Row 0: France
fr_cap = np.minimum(fr_freq["ClaimNb"].values, 4)
fr_cnt = pd.Series(fr_cap).value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
b0 = axes[0, 0].bar(["0", "1", "2", "3", "≥4"], fr_cnt.values, color="#2166AC", alpha=0.85, width=0.58)
axes[0, 0].set_yscale("log")
for b, c in zip(b0, fr_cnt.values):
    axes[0, 0].text(b.get_x() + b.get_width() / 2, c * 1.2, f"{c/len(fr_freq)*100:.2f}%", ha="center", va="bottom", fontsize=7.5)
axes[0, 0].set_ylim(top=fr_cnt.max() * 4.0)
axes[0, 0].set_title("(a) France: Claim Count (3.68% Positive)")
axes[0, 0].set_xlabel("Claim Count")
axes[0, 0].set_ylabel("Policies (log scale)")
axes[0, 0].grid(axis="y", alpha=0.25)

bins_fr = np.logspace(np.log10(max(fr_sev["ClaimAmount"].min(), 1)), np.log10(fr_sev["ClaimAmount"].max()), 45)
axes[0, 1].hist(fr_sev["ClaimAmount"], bins=bins_fr, color="#1A9641", alpha=0.82)
axes[0, 1].set_xscale("log")
axes[0, 1].axvline(fr_sev["ClaimAmount"].median(), color="#D7191C", ls="--", lw=1.1, label=f"Median={fr_sev['ClaimAmount'].median():,.0f}€")
axes[0, 1].axvline(fr_sev["ClaimAmount"].quantile(0.99), color="#FF7F00", ls=":", lw=1.3, label=f"P99={fr_sev['ClaimAmount'].quantile(0.99):,.0f}€")
axes[0, 1].set_title("(b) France: Claim Severity (Heavy Tail)")
axes[0, 1].set_xlabel("Claim Amount (EUR, log scale)")
axes[0, 1].set_ylabel("Claims")
axes[0, 1].legend(fontsize=8, frameon=False)
axes[0, 1].grid(axis="y", alpha=0.25)

fr_freq["ExpClip"] = fr_freq["Exposure"].clip(upper=1.0)
bm_bins = [50, 51, 60, 70, 80, 90, 100, 120, 230]
bm_lbl = ["50", "51–60", "61–70", "71–80", "81–90", "91–100", "101–120", ">120"]
fr_freq["bm_bin"] = pd.cut(fr_freq["BonusMalus"], bins=bm_bins, labels=bm_lbl, include_lowest=True)
emp_fr = fr_freq.groupby("bm_bin", observed=False).agg(c=("ClaimNb", "sum"), e=("ExpClip", "sum"))
axes[0, 2].plot(range(len(emp_fr)), (emp_fr["c"] / emp_fr["e"]).values, "o-", color="#B2182B", lw=1.7, ms=4.5)
axes[0, 2].set_xticks(range(len(emp_fr)))
axes[0, 2].set_xticklabels(bm_lbl, rotation=28, ha="right", fontsize=7.8)
axes[0, 2].set_title("(c) France: Empirical Freq. vs. Bonus–Malus")
axes[0, 2].set_xlabel("Bonus–Malus Bin")
axes[0, 2].set_ylabel("Annualized Claim Frequency")
axes[0, 2].grid(alpha=0.25)

# Row 1: Belgium
be_cap = np.minimum(be_df["nclaims"].values, 4)
be_cnt = pd.Series(be_cap).value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
b1 = axes[1, 0].bar(["0", "1", "2", "3", "≥4"], be_cnt.values, color="#4393C3", alpha=0.85, width=0.58)
axes[1, 0].set_yscale("log")
for b, c in zip(b1, be_cnt.values):
    axes[1, 0].text(b.get_x() + b.get_width() / 2, c * 1.2, f"{c/len(be_df)*100:.2f}%", ha="center", va="bottom", fontsize=7.5)
axes[1, 0].set_ylim(top=be_cnt.max() * 4.0)
axes[1, 0].set_title("(d) Belgium: Claim Count (11.20% Positive)")
axes[1, 0].set_xlabel("Claim Count")
axes[1, 0].set_ylabel("Policies (log scale)")
axes[1, 0].grid(axis="y", alpha=0.25)

be_pos = be_df[be_df["nclaims"] > 0]
be_avg = be_pos["amount"] / be_pos["nclaims"]
bins_be = np.logspace(np.log10(max(be_avg.min(), 1)), np.log10(be_avg.max()), 45)
axes[1, 1].hist(be_avg, bins=bins_be, color="#66C2A5", alpha=0.85)
axes[1, 1].set_xscale("log")
axes[1, 1].axvline(be_avg.median(), color="#D7191C", ls="--", lw=1.1, label=f"Median={be_avg.median():,.0f}€")
axes[1, 1].axvline(be_avg.quantile(0.99), color="#FF7F00", ls=":", lw=1.3, label=f"P99={be_avg.quantile(0.99):,.0f}€")
axes[1, 1].set_title("(e) Belgium: Policy Avg. Severity")
axes[1, 1].set_xlabel("Average Severity (EUR, log scale)")
axes[1, 1].set_ylabel("Policies")
axes[1, 1].legend(fontsize=8, frameon=False)
axes[1, 1].grid(axis="y", alpha=0.25)

emp_be = be_df.groupby("bm").agg(c=("nclaims", "sum"), e=("expo", "sum"))
axes[1, 2].plot(emp_be.index, (emp_be["c"] / emp_be["e"]).values, "o-", color="#D6604D", lw=1.7, ms=4)
axes[1, 2].set_title("(f) Belgium: Empirical Freq. vs. Bonus–Malus")
axes[1, 2].set_xlabel("Bonus–Malus Level (0–22)")
axes[1, 2].set_ylabel("Annualized Claim Frequency")
axes[1, 2].grid(alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "en_fig01_cross_country_eda.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG_DIR / "en_fig01_cross_country_eda.pdf", bbox_inches="tight")
plt.close(fig)

# ── Figure 2: Lorenz & Decile Calibration for Both Countries (2x2) ───────────
print("[2/5] Generating en_fig02_lorenz_calibration_both.png ...")
fr_oof = np.load(FR_RAW / "04_oof_preds.npz")
be_oof = np.load(BE_RES / "be_03_oof_preds.npz")
fr_met = pd.read_csv(FR_REF / "fr_04_pp_metrics.csv").set_index("模型")
be_met = pd.read_csv(BE_RES / "be_03_pp_metrics.csv").set_index("模型")

EN_MAP = {
    "两阶段GLM": "Two-Stage GLM",
    "Tweedie_GLM": "Tweedie GLM",
    "端到端XGBoost": "E2E XGBoost",
    "端到端XGB_平衡后校准": "E2E XGB (Calibrated)",
    "端到端LightGBM": "E2E LightGBM",
    "混合A_GLM频×LGB严": "Hybrid A (GLM-F × LGB-S)",
    "混合B_LGB频×GLM严": "Hybrid B (LGB-F × GLM-S)",
    "混合B_单调约束": "Hybrid B (Monotonic)",
    "两阶段LGB": "Two-Stage LGB",
}
PAL = {
    "两阶段GLM": "#1F78B4", "Tweedie_GLM": "#A6CEE3", "端到端XGBoost": "#33A02C",
    "端到端XGB_平衡后校准": "#66C2A5", "端到端LightGBM": "#B2DF8A",
    "混合A_GLM频×LGB严": "#FF7F00", "混合B_LGB频×GLM严": "#E31A1C",
    "混合B_单调约束": "#FB9A99", "两阶段LGB": "#6A3D9A",
}

def plot_lorenz_panel(ax, oof_z, met_df, keys, title):
    y, w = oof_z["y_pp"], oof_z["w_exp"]
    for m in keys:
        p = oof_z[m]
        order = np.argsort(p, kind="mergesort")
        ws, ls = w[order], y[order] * w[order]
        idx = np.linspace(0, len(ws) - 1, 500, dtype=int)
        cw = np.cumsum(ws)[idx] / ws.sum()
        cl = np.cumsum(ls)[idx] / ls.sum()
        g = met_df.loc[m, "Gini"]
        lw = 2.1 if m in ("混合B_LGB频×GLM严", "两阶段GLM") else 1.3
        ls_style = "--" if ("单调" in m or "后校准" in m) else "-"
        ax.plot(cw, cl, color=PAL[m], lw=lw, ls=ls_style, label=f"{EN_MAP[m]} ({g:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.9, label="Random (0.000)")
    ax.set_title(title)
    ax.set_xlabel("Cumulative Exposure Share")
    ax.set_ylabel("Cumulative Actual Loss Share")
    ax.legend(fontsize=7.3, frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

def plot_cal_panel(ax, oof_z, keys, title):
    y, w = oof_z["y_pp"], oof_z["w_exp"]
    mx = 0
    for m in keys:
        p = oof_z[m]
        dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        pd_l, ad_l = [], []
        for k in range(10):
            mk = (dec.values == k)
            wk = w[mk].sum()
            pd_l.append(np.sum(p[mk] * w[mk]) / wk)
            ad_l.append(np.sum(y[mk] * w[mk]) / wk)
        mx = max(mx, max(pd_l), max(ad_l))
        ax.plot(pd_l, ad_l, "o-", color=PAL[m], lw=1.9 if "混合B" in m else 1.3, ms=4, label=EN_MAP[m])
    ax.plot([0, mx * 1.05], [0, mx * 1.05], "k--", lw=0.9, label="Perfect Calibration")
    ax.set_title(title)
    ax.set_xlabel("Mean Predicted Pure Premium (EUR)")
    ax.set_ylabel("Mean Actual Pure Premium (EUR)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.2))
fig.suptitle("Exposure-Weighted Lorenz Curves and Decile Calibration: France vs. Belgium",
             fontsize=12.5, fontweight="bold")
fr_keys = ["两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端LightGBM", "混合A_GLM频×LGB严", "混合B_LGB频×GLM严", "两阶段LGB"]
be_keys = ["两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端XGB_平衡后校准", "混合A_GLM频×LGB严", "混合B_LGB频×GLM严", "混合B_单调约束", "两阶段LGB"]
plot_lorenz_panel(axes[0, 0], fr_oof, fr_met, fr_keys, "(a) France (freMTPL2): Lorenz Curves")
plot_cal_panel(axes[0, 1], fr_oof, ["两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端LightGBM", "混合B_LGB频×GLM严"], "(b) France (freMTPL2): Decile Calibration")
plot_lorenz_panel(axes[1, 0], be_oof, be_met, be_keys, "(c) Belgium (beMTPL97): Lorenz Curves")
plot_cal_panel(axes[1, 1], be_oof, ["两阶段GLM", "端到端XGBoost", "端到端XGB_平衡后校准", "混合B_LGB频×GLM严", "混合B_单调约束"], "(d) Belgium (beMTPL97): Decile Calibration")

plt.tight_layout()
fig.savefig(FIG_DIR / "en_fig02_lorenz_calibration_both.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG_DIR / "en_fig02_lorenz_calibration_both.pdf", bbox_inches="tight")
plt.close(fig)

# ── Figure 3: Cross-Country Synthesis (2x2) ──────────────────────────────────
print("[3/5] Generating en_fig03_cross_country_summary.png ...")
core = ["两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端LightGBM", "混合A_GLM频×LGB严", "混合B_LGB频×GLM严", "两阶段LGB"]
slbl = ["2S-GLM", "Tweedie", "E2E-XGB", "E2E-LGB", "Hybrid A", "Hybrid B", "2S-LGB"]
x = np.arange(len(core))
w = 0.36

fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4))
fig.suptitle("Cross-Country Synthesis: Relative Gain, Portfolio Balance, and Significant Actuarial Prior Alignment",
             fontsize=12, fontweight="bold")

fr_d = fr_met.loc[core, "Tweedie_Dev"].values - fr_met.loc["两阶段GLM", "Tweedie_Dev"]
be_d = be_met.loc[core, "Tweedie_Dev"].values - be_met.loc["两阶段GLM", "Tweedie_Dev"]
axes[0, 0].bar(x - w/2, fr_d, w, label="France (freMTPL2)", color="#2166AC", alpha=0.88)
axes[0, 0].bar(x + w/2, be_d, w, label="Belgium (beMTPL97)", color="#D6604D", alpha=0.88)
axes[0, 0].axhline(0, color="black", lw=0.8, ls="--")
axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(slbl, rotation=20, ha="right")
axes[0, 0].set_ylabel("Δ Tweedie Deviance vs. 2S-GLM (↓ better)")
axes[0, 0].set_title("(a) Relative Deviance Reduction")
axes[0, 0].legend(fontsize=8.5, frameon=False); axes[0, 0].grid(axis="y", alpha=0.25)

fr_g = fr_met.loc[core, "Gini"].values - fr_met.loc["两阶段GLM", "Gini"]
be_g = be_met.loc[core, "Gini"].values - be_met.loc["两阶段GLM", "Gini"]
axes[0, 1].bar(x - w/2, fr_g, w, label="France (freMTPL2)", color="#2166AC", alpha=0.88)
axes[0, 1].bar(x + w/2, be_g, w, label="Belgium (beMTPL97)", color="#D6604D", alpha=0.88)
axes[0, 1].axhline(0, color="black", lw=0.8, ls="--")
axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(slbl, rotation=20, ha="right")
axes[0, 1].set_ylabel("Δ Insurance Gini vs. 2S-GLM (↑ better)")
axes[0, 1].set_title("(b) Relative Risk-Ranking Gain")
axes[0, 1].legend(fontsize=8.5, frameon=False); axes[0, 1].grid(axis="y", alpha=0.25)

axes[1, 0].bar(x - w/2, fr_met.loc[core, "总赔付比"].values, w, label="France (freMTPL2)", color="#2166AC", alpha=0.88)
axes[1, 0].bar(x + w/2, be_met.loc[core, "总赔付比"].values, w, label="Belgium (beMTPL97)", color="#D6604D", alpha=0.88)
axes[1, 0].axhline(1.0, color="#B2182B", lw=1.2, ls="--", label="Exact Balance = 1.0")
axes[1, 0].set_ylim(0.75, 1.08)
axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(slbl, rotation=20, ha="right")
axes[1, 0].set_ylabel("Portfolio Balance Ratio")
axes[1, 0].set_title("(c) Portfolio-Level Loss Balance Ratio")
axes[1, 0].legend(fontsize=8, frameon=False, loc="lower left"); axes[1, 0].grid(axis="y", alpha=0.25)

# (d) Significant Non-Spatial Actuarial Prior Consistency (CAR_sig) vs All-Variable CAR
# France: Freq 5/5 (100%), Sev 3/5 (60%, only 1 sig); Belgium: Freq sig non-spatial 3/3 (100%, all 3/6=50%), Sev 5/6 (83%, only 1 non-spatial sig)
xc = np.arange(2)
axes[1, 1].bar(xc - 0.20, [100.0, 100.0], 0.25, label="Freq. CAR_sig (GLM p<0.05, non-spatial)", color="#2166AC", alpha=0.9)
axes[1, 1].bar(xc + 0.06, [60.0, 83.3], 0.25, label="Severity All-Feature CAR", color="#FF7F00", alpha=0.85)
axes[1, 1].bar(xc + 0.32, [20.0, 25.0], 0.25, label="Severity Significant Non-Spatial Share", color="#BDBDBD", alpha=0.9)
for i, vals in enumerate([(100.0, 60.0, 20.0), (100.0, 83.3, 25.0)]):
    axes[1, 1].text(i - 0.20, vals[0] + 2, "100%", ha="center", fontsize=8, fontweight="bold")
    axes[1, 1].text(i + 0.06, vals[1] + 2, f"{vals[1]:.0f}%", ha="center", fontsize=8)
    axes[1, 1].text(i + 0.32, vals[2] + 2, f"{vals[2]:.0f}%", ha="center", fontsize=8)
axes[1, 1].set_xticks(xc + 0.06)
axes[1, 1].set_xticklabels(["France (freMTPL2)\nN=677,991", "Belgium (beMTPL97)\nN=163,212"])
axes[1, 1].set_ylim(0, 122)
axes[1, 1].set_ylabel("Percentage (%)")
axes[1, 1].set_title("(d) Symmetric SHAP Prior Alignment & Signal Density")
axes[1, 1].legend(fontsize=7.5, frameon=False, loc="upper right"); axes[1, 1].grid(axis="y", alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "en_fig03_cross_country_summary.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG_DIR / "en_fig03_cross_country_summary.pdf", bbox_inches="tight")
plt.close(fig)

# ── Figure 4: Frequency SHAP Marginal Effects vs GLM (France & Belgium 2x2) ──
print("[4/5] Generating en_fig04_shap_marginal_effects.png ...")
with open(FR_RAW / "04_tuning_log.json", encoding="utf-8") as f:
    fr_tlog = json.load(f)
with open(BE_RES / "be_03_tuning_log.json", encoding="utf-8") as f:
    be_tlog = json.load(f)

# France freq GLM & LGB
fr_freq["Exposure"] = fr_freq["Exposure"].clip(upper=1.0)
fr_freq["log_Exposure"] = np.log(fr_freq["Exposure"])
fr_freq["log_Density"] = np.log1p(fr_freq["Density"])
fr_freq["BM_c"] = fr_freq["BonusMalus"] - fr_freq["BonusMalus"].mean()
FR_CATS = ["Area", "VehBrand", "VehGas", "Region"]
FR_FEATS = ["VehPower", "VehAge", "DrivAge", "BM_c", "log_Density"] + FR_CATS
fr_enc = OrdinalEncoder(dtype=np.float32)
X_fr = fr_freq[FR_FEATS].copy()
X_fr[FR_CATS] = fr_enc.fit_transform(X_fr[FR_CATS].astype(str))
X_fr_m = X_fr.values.astype(np.float32)
for c in FR_CATS:
    fr_freq[c] = fr_freq[c].astype("category")
m_fr_f = smf.glm("ClaimNb ~ VehPower + VehAge + DrivAge + BM_c + VehBrand + VehGas + Area + log_Density + Region",
                 data=fr_freq, family=sm.families.Poisson(), offset=fr_freq["log_Exposure"]).fit()
bst_fr_f = lgb.train(
    dict(fr_tlog["models"]["LightGBM频率端"]["best_params"], objective="poisson", subsample_freq=1, seed=SEED, verbosity=-1),
    lgb.Dataset(X_fr_m, label=fr_freq["ClaimNb"].values, init_score=fr_freq["log_Exposure"].values, categorical_feature=[5, 6, 7, 8]),
    num_boost_round=200,
)
idx_fr = RNG.choice(len(fr_freq), 8000, replace=False)
Xf_fr = pd.DataFrame(X_fr_m[idx_fr], columns=FR_FEATS)
sv_fr = pd.DataFrame(shap.TreeExplainer(bst_fr_f).shap_values(Xf_fr), columns=FR_FEATS)

# Belgium freq GLM & LGB
be_df["log_expo"] = np.log(be_df["expo"])
be_df["bm_c"] = be_df["bm"] - be_df["bm"].mean()
BE_CATS = ["coverage", "sex", "fuel", "use", "fleet", "region_be"]
BE_FEATS = ["ageph", "bm_c", "power", "agec", "long", "lat"] + BE_CATS
be_enc = OrdinalEncoder(dtype=np.float32)
X_be = be_df[BE_FEATS].copy()
X_be[BE_CATS] = be_enc.fit_transform(X_be[BE_CATS].astype(str))
X_be_m = X_be.values.astype(np.float32)
for c in BE_CATS:
    be_df[c] = be_df[c].astype("category")
m_be_f = smf.glm("nclaims ~ ageph + bm_c + power + agec + long + lat + coverage + sex + fuel + use + fleet + region_be",
                 data=be_df, family=sm.families.Poisson(), offset=be_df["log_expo"]).fit()
bst_be_f = lgb.train(
    dict(be_tlog["models"]["LightGBM频率端"]["best_params"], objective="poisson", subsample_freq=1, seed=SEED, verbosity=-1),
    lgb.Dataset(X_be_m, label=be_df["nclaims"].values, init_score=be_df["log_expo"].values, categorical_feature=[6, 7, 8, 9, 10, 11]),
    num_boost_round=180,
)
idx_be = RNG.choice(len(be_df), 8000, replace=False)
Xf_be = pd.DataFrame(X_be_m[idx_be], columns=BE_FEATS)
sv_be = pd.DataFrame(shap.TreeExplainer(bst_be_f).shap_values(Xf_be), columns=BE_FEATS)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
fig.suptitle("Frequency Marginal Effects: Poisson GLM Log-Linear Trend vs. LightGBM SHAP Nonlinearity",
             fontsize=12, fontweight="bold")

panels = [
    (axes[0, 0], Xf_fr, sv_fr, m_fr_f, "BM_c", "France: Centered Bonus–Malus (BM_c)", (-15, 70)),
    (axes[0, 1], Xf_fr, sv_fr, m_fr_f, "DrivAge", "France: Driver Age (Years)", (18, 85)),
    (axes[1, 0], Xf_be, sv_be, m_be_f, "bm_c", "Belgium: Centered Bonus–Malus (bm_c)", (-6, 15)),
    (axes[1, 1], Xf_be, sv_be, m_be_f, "ageph", "Belgium: Policyholder Age (Years)", (18, 85)),
]
for ax, Xsub, Ssub, glm_m, feat, title, xlim in panels:
    xv = Xsub[feat].values
    yv = Ssub[feat].values
    m = (xv >= xlim[0]) & (xv <= xlim[1])
    xv, yv = xv[m], yv[m]
    si = RNG.choice(len(xv), min(2200, len(xv)), replace=False)
    ax.scatter(xv[si], yv[si], s=3, alpha=0.16, color="#4393C3", rasterized=True, label="SHAP samples")
    qb = pd.qcut(xv, 14, duplicates="drop")
    grp = pd.DataFrame({"x": xv, "y": yv}).groupby(qb, observed=False).mean()
    ax.plot(grp["x"].values, grp["y"].values, "o-", color="#D7191C", lw=1.9, ms=4, label="SHAP binned mean")
    coef = float(glm_m.params[feat])
    xg = np.linspace(xv.min(), xv.max(), 100)
    yg = coef * (xg - xv.mean()) + yv.mean()
    ax.plot(xg, yg, "--", color="#1F78B4", lw=1.7, label=f"Poisson GLM (β={coef:+.4f})")
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_title(title)
    ax.set_ylabel("Log-Frequency SHAP Contribution")
    ax.legend(fontsize=7.8, frameon=False)
    ax.grid(alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "en_fig04_shap_marginal_effects.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG_DIR / "en_fig04_shap_marginal_effects.pdf", bbox_inches="tight")
plt.close(fig)

# ── Figure 5: France Feature Ablation + Belgium Paired Differences (1x2) ─────
print("[5/5] Generating en_fig05_ablation_and_paired.png ...")
fr_abl = pd.read_csv(FR_RAW / "06_ablation_features.csv")
be_pair = pd.read_csv(BE_RES / "be_04_paired_tests.csv")

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
fig.suptitle("Feature-Group Ablation (France) and Paired Bootstrap Inference (Belgium)", fontsize=12, fontweight="bold")

glbl = ["G1: Vehicle Only", "G2: +Driver & BM", "G3: +Geo (Full)"]
glm_g = fr_abl[fr_abl["模型"] == "两阶段GLM"]["Gini"].values
hyb_g = fr_abl[fr_abl["模型"] == "混合B_LGB频×GLM严"]["Gini"].values
xg = np.arange(3)
axes[0].bar(xg - 0.17, glm_g, 0.34, label="Two-Stage GLM", color="#1F78B4", alpha=0.88)
axes[0].bar(xg + 0.17, hyb_g, 0.34, label="Hybrid B (LGB-F × GLM-S)", color="#E31A1C", alpha=0.88)
for i in range(3):
    axes[0].text(i - 0.17, glm_g[i] + 0.008, f"{glm_g[i]:.3f}", ha="center", fontsize=8)
    axes[0].text(i + 0.17, hyb_g[i] + 0.008, f"{hyb_g[i]:.3f}", ha="center", fontsize=8)
axes[0].set_xticks(xg); axes[0].set_xticklabels(glbl)
axes[0].set_ylabel("Fold-0 Insurance Gini (↑ better)")
axes[0].set_ylim(0, 0.46)
axes[0].set_title("(a) France Feature-Group Ablation")
axes[0].legend(fontsize=8.5, frameon=False)
axes[0].grid(axis="y", alpha=0.25)

# Right: Belgium paired ΔTweedie Deviance 95% CI (Hybrid B & Monotonic Hybrid B vs baselines)
sel_pairs = [
    ("混合B_LGB频×GLM严 vs 两阶段GLM", "Hybrid B vs. 2S-GLM"),
    ("混合B_单调约束 vs 两阶段GLM", "Mono Hybrid B vs. 2S-GLM"),
    ("混合B_LGB频×GLM严 vs 端到端XGBoost", "Hybrid B vs. E2E-XGB"),
    ("混合B_LGB频×GLM严 vs 端到端XGB_平衡后校准", "Hybrid B vs. Calib. E2E-XGB"),
    ("混合B_LGB频×GLM严 vs 端到端LightGBM", "Hybrid B vs. E2E-LGB"),
    ("混合B_单调约束 vs 混合B_LGB频×GLM严", "Mono Hybrid B vs. Hybrid B"),
]
bp_idx = be_pair.set_index("比较对(A vs B)")
y_pos = np.arange(len(sel_pairs))
means, lo_e, hi_e, lbls = [], [], [], []
for raw_k, en_k in sel_pairs:
    row = bp_idx.loc[raw_k]
    m = float(row["ΔTweedie_Dev"])
    ci = row["ΔTD_95%CI"].strip("[]").split(",")
    lo, hi = float(ci[0]), float(ci[1])
    means.append(m); lo_e.append(m - lo); hi_e.append(hi - m); lbls.append(en_k)

axes[1].errorbar(means, y_pos, xerr=[lo_e, hi_e], fmt="o", color="#B2182B", capsize=4, ms=5.5, lw=1.7)
axes[1].axvline(0, color="black", lw=0.9, ls="--")
axes[1].set_yticks(y_pos); axes[1].set_yticklabels(lbls, fontsize=8.5)
axes[1].invert_yaxis()
axes[1].set_xlabel("Δ Tweedie Deviance with 95% Bootstrap CI (<0 favors A)")
axes[1].set_title("(b) Belgium Paired Bootstrap Deviance Tests")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "en_fig05_ablation_and_paired.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG_DIR / "en_fig05_ablation_and_paired.pdf", bbox_inches="tight")
plt.close(fig)

print("✓ All 5 English 300 DPI journal figures saved to 期刊版/论文编写/图表/")
