# -*- coding: utf-8 -*-
"""
04_be_shap_and_eval.py：比利时 beMTPL97 对称口径 SHAP 一致性 + Bootstrap 95% CI + 配对检验 + 5×5 稳定性 + 跨国（法 vs 比）对比图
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
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
})

ROOT = Path(__file__).parent.parent
OUT = ROOT / "代码" / "results"
REF = ROOT / "论文资料" / "参考基线"
FIG_DIR = ROOT / "论文编写" / "图表"
SEED = 2026
RNG = np.random.default_rng(SEED)

print("=" * 72)
print("04_be_shap_and_eval.py：比利时 SHAP 一致性、Bootstrap 推断与跨国汇总")
print("=" * 72)

# ── 1. 对称口径 SHAP 一致性检验（频率端 & 严重度端）─────────────────────────
df = pd.read_csv(OUT / "be_clean.csv")
with open(OUT / "be_03_tuning_log.json", encoding="utf-8") as f:
    tlog = json.load(f)

df["log_expo"] = np.log(df["expo"])
df["bm_c"] = df["bm"] - df["bm"].mean()

CATS = ["coverage", "sex", "fuel", "use", "fleet", "region_be"]
CONT = ["ageph", "bm_c", "power", "agec", "long", "lat"]
FEATS = CONT + CATS
CAT_IDX = [FEATS.index(c) for c in CATS]

enc = OrdinalEncoder(dtype=np.float32)
X_df = df[FEATS].copy()
X_df[CATS] = enc.fit_transform(X_df[CATS].astype(str))
X_all = X_df.values.astype(np.float32)

df_glm = df.copy()
for c in CATS:
    df_glm[c] = df_glm[c].astype("category")
RHS = "ageph + bm_c + power + agec + long + lat + coverage + sex + fuel + use + fleet + region_be"

print("\n[1] 对称口径 SHAP 一致性检验（比利时 beMTPL97）...")
m_f_glm = smf.glm(f"nclaims ~ {RHS}", data=df_glm, family=sm.families.Poisson(), offset=df_glm["log_expo"]).fit()
p_f = dict(tlog["models"]["LightGBM频率端"]["best_params"], objective="poisson", subsample_freq=1, seed=SEED, verbosity=-1)
bst_f = lgb.train(
    p_f,
    lgb.Dataset(X_all, label=df["nclaims"].values, init_score=df["log_expo"].values, categorical_feature=CAT_IDX),
    num_boost_round=220,
)
idx_f = RNG.choice(len(df), 12000, replace=False)
Xf_sub = pd.DataFrame(X_all[idx_f], columns=FEATS)
sv_f_df = pd.DataFrame(shap.TreeExplainer(bst_f).shap_values(Xf_sub), columns=FEATS)

pos_mask = df["nclaims"].values > 0
df_sev = df_glm.loc[pos_mask].copy()
df_sev["avg_sev"] = df_sev["amount"] / df_sev["nclaims"]
m_s_glm = smf.glm(
    f"avg_sev ~ {RHS}", data=df_sev,
    family=sm.families.Gamma(link=sm.families.links.Log()),
    var_weights=df_sev["nclaims"].values,
).fit()
X_pos = X_all[pos_mask]
p_s = dict(tlog["models"]["LightGBM严重度端"]["best_params"], objective="gamma", subsample_freq=1, seed=SEED, verbosity=-1)
bst_s = lgb.train(
    p_s,
    lgb.Dataset(X_pos, label=df_sev["avg_sev"].values, weight=df_sev["nclaims"].values, categorical_feature=CAT_IDX),
    num_boost_round=180,
)
idx_s = RNG.choice(len(df_sev), min(10000, len(df_sev)), replace=False)
Xs_sub = pd.DataFrame(X_pos[idx_s], columns=FEATS)
sv_s_df = pd.DataFrame(shap.TreeExplainer(bst_s).shap_values(Xs_sub), columns=FEATS)

def build_cons(glm_m, X_sub, sv_df, label):
    rows = []
    for feat in CONT:
        coef = float(glm_m.params[feat])
        pval = float(glm_m.pvalues[feat])
        r, sp = stats.spearmanr(X_sub[feat].values, sv_df[feat].values)
        gd = "+" if coef > 0 else "-"
        sd = "+" if r > 0 else "-"
        rows.append({
            "端别": label, "特征": feat, "GLM系数": round(coef, 5), "GLM_p值": f"{pval:.3e}",
            "GLM显著": bool(pval < 0.05), "GLM方向": gd, "SHAP_Spearman_r": round(float(r), 4),
            "SHAP方向": sd, "符号一致": bool(gd == sd), "SHAP平均绝对值": round(float(sv_df[feat].abs().mean()), 4),
        })
    return pd.DataFrame(rows)

cons_f = build_cons(m_f_glm, Xf_sub, sv_f_df, "频率端")
cons_s = build_cons(m_s_glm, Xs_sub, sv_s_df, "严重度端")
cons_f.to_csv(OUT / "be_04_shap_consistency_freq.csv", index=False, encoding="utf-8-sig")
cons_s.to_csv(OUT / "be_04_shap_consistency_sev.csv", index=False, encoding="utf-8-sig")

car_f = cons_f["符号一致"].mean() * 100
car_s = cons_s["符号一致"].mean() * 100
print(f"    比利时频率端 CAR = {car_f:.1f}% ({cons_f['符号一致'].sum()}/{len(cons_f)})：")
print(cons_f[["特征", "GLM系数", "GLM_p值", "GLM方向", "SHAP_Spearman_r", "SHAP方向", "符号一致"]].to_string(index=False))
print(f"    比利时严重度端 CAR = {car_s:.1f}% ({cons_s['符号一致'].sum()}/{len(cons_s)})：")
print(cons_s[["特征", "GLM系数", "GLM_p值", "GLM方向", "SHAP_Spearman_r", "SHAP方向", "符号一致"]].to_string(index=False))

# ── 2. Poisson Bootstrap 95% CI 与配对检验 ────────────────────────────────────
print("\n[2] Poisson Bootstrap 95% CI 与配对检验...")
oof_npz = np.load(OUT / "be_03_oof_preds.npz")
y_pp = oof_npz["y_pp"]
w_exp = oof_npz["w_exp"]
N = len(y_pp)

MODELS = [
    "两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端XGB_平衡后校准",
    "端到端LightGBM", "混合A_GLM频×LGB严", "混合B_LGB频×GLM严", "混合B_单调约束", "两阶段LGB",
]
oof = {m: oof_npz[m] for m in MODELS}

def td_vec(y, mu, p=1.5):
    mu = np.maximum(mu, 1e-6)
    return 2.0 * (
        np.where(y > 0, (y ** (2.0 - p)) / ((1.0 - p) * (2.0 - p)), 0.0)
        - y * (mu ** (1.0 - p)) / (1.0 - p)
        + (mu ** (2.0 - p)) / (2.0 - p)
    )

dev_vecs = {m: td_vec(y_pp, oof[m], p=1.5) for m in MODELS}
orders = {m: np.argsort(oof[m], kind="mergesort") for m in MODELS}
B_FAST, B_RANK = 500, 200
boot_td = {m: np.zeros(B_FAST) for m in MODELS}
boot_ratio = {m: np.zeros(B_FAST) for m in MODELS}
boot_gini = {m: np.zeros(B_RANK) for m in MODELS}

rng = np.random.default_rng(SEED)
for b in range(B_FAST):
    wb = w_exp * rng.poisson(1.0, size=N)
    wsum = np.sum(wb)
    asum = np.sum(y_pp * wb)
    for m in MODELS:
        boot_td[m][b] = np.sum(dev_vecs[m] * wb) / wsum
        boot_ratio[m][b] = np.sum(oof[m] * wb) / asum

for b in range(B_RANK):
    wb = w_exp * rng.poisson(1.0, size=N)
    lb = y_pp * wb
    wsum, lsum = np.sum(wb), np.sum(lb)
    for m in MODELS:
        om = orders[m]
        cw = np.concatenate([[0.0], np.cumsum(wb[om]) / wsum])
        cl = np.concatenate([[0.0], np.cumsum(lb[om]) / lsum])
        boot_gini[m][b] = 1.0 - 2.0 * float(np.trapezoid(cl, cw))

rows_b = []
for m in MODELS:
    rows_b.append({
        "模型": m,
        "Tweedie_Dev": round(float(np.mean(boot_td[m])), 4),
        "TD_CI95": f"[{np.percentile(boot_td[m], 2.5):.3f}, {np.percentile(boot_td[m], 97.5):.3f}]",
        "Gini": round(float(np.mean(boot_gini[m])), 4),
        "Gini_CI95": f"[{np.percentile(boot_gini[m], 2.5):.4f}, {np.percentile(boot_gini[m], 97.5):.4f}]",
        "总赔付比": round(float(np.mean(boot_ratio[m])), 4),
    })
df_boot = pd.DataFrame(rows_b)
df_boot.to_csv(OUT / "be_04_metrics_bootstrap.csv", index=False, encoding="utf-8-sig")

pairs = [
    ("混合B_LGB频×GLM严", "两阶段GLM"),
    ("混合A_GLM频×LGB严", "两阶段GLM"),
    ("两阶段LGB", "两阶段GLM"),
    ("两阶段LGB", "混合B_LGB频×GLM严"),
    ("混合B_LGB频×GLM严", "端到端XGBoost"),
    ("混合B_LGB频×GLM严", "端到端XGB_平衡后校准"),
    ("混合B_LGB频×GLM严", "端到端LightGBM"),
    ("混合B_单调约束", "混合B_LGB频×GLM严"),
    ("混合B_单调约束", "两阶段GLM"),
]
p_rows = []
for m1, m0 in pairs:
    d_td = boot_td[m1] - boot_td[m0]
    p_td = float(2.0 * min(np.mean(d_td <= 0), np.mean(d_td >= 0)))
    d_gn = boot_gini[m1] - boot_gini[m0]
    p_gn = float(2.0 * min(np.mean(d_gn <= 0), np.mean(d_gn >= 0)))
    p_rows.append({
        "比较对(A vs B)": f"{m1} vs {m0}",
        "ΔTweedie_Dev": round(float(np.mean(d_td)), 4),
        "ΔTD_95%CI": f"[{np.percentile(d_td, 2.5):.4f}, {np.percentile(d_td, 97.5):.4f}]",
        "TD_p值": f"{max(p_td, 1/B_FAST):.4f}" if p_td > 0 else f"<{1/B_FAST:.4f}",
        "ΔGini": round(float(np.mean(d_gn)), 4),
        "ΔGini_95%CI": f"[{np.percentile(d_gn, 2.5):.4f}, {np.percentile(d_gn, 97.5):.4f}]",
        "Gini_p值": f"{max(p_gn, 1/B_RANK):.4f}" if p_gn > 0 else f"<{1/B_RANK:.4f}",
    })
df_pair = pd.DataFrame(p_rows)
df_pair.to_csv(OUT / "be_04_paired_tests.csv", index=False, encoding="utf-8-sig")
print(df_pair.to_string(index=False))

# ── 3. 5×5 (25 折) 重复分层 CV 稳定性检验（两阶段GLM vs 混合B）──────────────
print("\n[3] 5×5 重复分层 CV 稳定性检验（25 折）...")
fold_mat = np.load(OUT / "be_00_sample_splits.npz")["fold_matrix"]
cv_rows = []
for rep in range(5):
    f_r = fold_mat[rep]
    for k in range(5):
        tr_i = np.where(f_r != k)[0]
        te_i = np.where(f_r == k)[0]
        d_tr = df_glm.iloc[tr_i].copy()
        d_te = df_glm.iloc[te_i].copy()
        bm_m = d_tr["bm"].mean()
        d_tr["bm_c"] = d_tr["bm"] - bm_m
        d_te["bm_c"] = d_te["bm"] - bm_m
        d_tr_s = d_tr[d_tr["nclaims"] > 0].copy()
        d_tr_s["avg_sev"] = d_tr_s["amount"] / d_tr_s["nclaims"]

        mf = smf.glm(f"nclaims ~ {RHS}", data=d_tr, family=sm.families.Poisson(), offset=d_tr["log_expo"]).fit()
        ms = smf.glm(f"avg_sev ~ {RHS}", data=d_tr_s, family=sm.families.Gamma(link=sm.families.links.Log()), var_weights=d_tr_s["nclaims"].values).fit()
        ps = np.asarray(ms.predict(d_te), dtype=float)
        pp_glm = np.asarray(mf.predict(d_te), dtype=float) * ps

        # LGB freq（严格使用训练折内 10% 分层早停，与主实验口径一致）
        sss_k = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED + rep * 10 + k)
        itr_r, iva_r = next(sss_k.split(np.zeros(len(tr_i)), np.minimum(d_tr["nclaims"].values, 2)))
        itr_k, iva_k = tr_i[itr_r], tr_i[iva_r]
        dtr_k = lgb.Dataset(X_all[itr_k], label=df["nclaims"].values[itr_k], init_score=df["log_expo"].values[itr_k], categorical_feature=CAT_IDX)
        dva_k = lgb.Dataset(X_all[iva_k], label=df["nclaims"].values[iva_k], init_score=df["log_expo"].values[iva_k], categorical_feature=CAT_IDX, reference=dtr_k)
        bst_k = lgb.train(
            dict(p_f, seed=SEED + rep * 10 + k),
            dtr_k,
            num_boost_round=400,
            valid_sets=[dva_k],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        pp_hyb = np.exp(bst_k.predict(X_all[te_i], raw_score=True)) * ps

        def _g(yt, yp, ww):
            o = np.argsort(yp, kind="mergesort")
            ws, ls = ww[o], yt[o] * ww[o]
            return 1.0 - 2.0 * float(np.trapezoid(np.concatenate([[0], np.cumsum(ls)/ls.sum()]), np.concatenate([[0], np.cumsum(ws)/ws.sum()])))

        cv_rows.append({
            "repeat": rep, "fold": k,
            "GLM_TD": float(np.average(td_vec(y_pp[te_i], pp_glm), weights=w_exp[te_i])),
            "GLM_Gini": _g(y_pp[te_i], pp_glm, w_exp[te_i]),
            "HybB_TD": float(np.average(td_vec(y_pp[te_i], pp_hyb), weights=w_exp[te_i])),
            "HybB_Gini": _g(y_pp[te_i], pp_hyb, w_exp[te_i]),
        })
    print(f"    Repeat {rep} 完成")

df_cv = pd.DataFrame(cv_rows)
df_cv.to_csv(OUT / "be_04_cv5x5_stability.csv", index=False, encoding="utf-8-sig")
print(f"    比利时 5×5 (25折) 两阶段GLM: Dev={df_cv['GLM_TD'].mean():.3f}±{df_cv['GLM_TD'].std():.3f}, Gini={df_cv['GLM_Gini'].mean():.4f}±{df_cv['GLM_Gini'].std():.4f}")
print(f"    比利时 5×5 (25折) 混合B:     Dev={df_cv['HybB_TD'].mean():.3f}±{df_cv['HybB_TD'].std():.3f}, Gini={df_cv['HybB_Gini'].mean():.4f}±{df_cv['HybB_Gini'].std():.4f}")

# ── 4. 跨国汇总对比表与 300 DPI 四联对比图（法国 freMTPL2 vs 比利时 beMTPL97）
fr_m = pd.read_csv(REF / "fr_04_pp_metrics.csv").set_index("模型")
be_m = pd.read_csv(OUT / "be_03_pp_metrics.csv").set_index("模型")

core_models = ["两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端LightGBM", "混合A_GLM频×LGB严", "混合B_LGB频×GLM严", "两阶段LGB"]
cross_rows = []
for m in core_models:
    cross_rows.append({
        "模型": m,
        "FR_TweedieDev": fr_m.loc[m, "Tweedie_Dev"],
        "FR_Gini": fr_m.loc[m, "Gini"],
        "FR_总赔付比": fr_m.loc[m, "总赔付比"],
        "BE_TweedieDev": be_m.loc[m, "Tweedie_Dev"],
        "BE_Gini": be_m.loc[m, "Gini"],
        "BE_总赔付比": be_m.loc[m, "总赔付比"],
    })
df_cross = pd.DataFrame(cross_rows)
df_cross.to_csv(OUT / "cross_country_summary.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.5))
fig.suptitle("跨国外部效度验证：法国（freMTPL2）与比利时（beMTPL97）对比汇总", fontsize=13, fontweight="bold")

x = np.arange(len(core_models))
short_lbl = ["两阶段GLM", "Tweedie", "E2E-XGB", "E2E-LGB", "混合A", "混合B", "两阶段LGB"]
bar_c = ["#1F78B4", "#A6CEE3", "#33A02C", "#B2DF8A", "#FF7F00", "#E31A1C", "#6A3D9A"]

# (a) 相对两阶段 GLM 的 Tweedie 偏差降幅（越负越好）
fr_delta = fr_m.loc[core_models, "Tweedie_Dev"].values - fr_m.loc["两阶段GLM", "Tweedie_Dev"]
be_delta = be_m.loc[core_models, "Tweedie_Dev"].values - be_m.loc["两阶段GLM", "Tweedie_Dev"]
w = 0.36
axes[0, 0].bar(x - w / 2, fr_delta, w, label="法国 freMTPL2", color="#2166AC", alpha=0.85)
axes[0, 0].bar(x + w / 2, be_delta, w, label="比利时 beMTPL97", color="#D6604D", alpha=0.85)
axes[0, 0].axhline(0, color="black", lw=0.8, ls="--")
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(short_lbl, rotation=22, ha="right", fontsize=8.5)
axes[0, 0].set_ylabel("Δ Tweedie 偏差（相对两阶段 GLM，越低越优）")
axes[0, 0].set_title("(a) 跨国 Tweedie 偏差相对改进")
axes[0, 0].legend(fontsize=8.5, frameon=False)
axes[0, 0].grid(axis="y", alpha=0.25)

# (b) 相对两阶段 GLM 的 Gini 增量（越正越好）
fr_dg = fr_m.loc[core_models, "Gini"].values - fr_m.loc["两阶段GLM", "Gini"]
be_dg = be_m.loc[core_models, "Gini"].values - be_m.loc["两阶段GLM", "Gini"]
axes[0, 1].bar(x - w / 2, fr_dg, w, label="法国 freMTPL2", color="#2166AC", alpha=0.85)
axes[0, 1].bar(x + w / 2, be_dg, w, label="比利时 beMTPL97", color="#D6604D", alpha=0.85)
axes[0, 1].axhline(0, color="black", lw=0.8, ls="--")
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(short_lbl, rotation=22, ha="right", fontsize=8.5)
axes[0, 1].set_ylabel("Δ 保险 Gini（相对两阶段 GLM，越高越优）")
axes[0, 1].set_title("(b) 跨国风险排序能力相对改进")
axes[0, 1].legend(fontsize=8.5, frameon=False)
axes[0, 1].grid(axis="y", alpha=0.25)

# (c) 组合总赔付平衡比（越近 1.0 越优）
axes[1, 0].bar(x - w / 2, fr_m.loc[core_models, "总赔付比"].values, w, label="法国 freMTPL2", color="#2166AC", alpha=0.85)
axes[1, 0].bar(x + w / 2, be_m.loc[core_models, "总赔付比"].values, w, label="比利时 beMTPL97", color="#D6604D", alpha=0.85)
axes[1, 0].axhline(1.0, color="#B2182B", lw=1.2, ls="--", label="完美平衡 = 1.0")
axes[1, 0].set_ylim(0.75, 1.08)
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(short_lbl, rotation=22, ha="right", fontsize=8.5)
axes[1, 0].set_ylabel("组合总赔付平衡比")
axes[1, 0].set_title("(c) 跨国组合总赔付平衡比对比")
axes[1, 0].legend(fontsize=8, frameon=False, loc="lower left")
axes[1, 0].grid(axis="y", alpha=0.25)

# (d) 对称口径 SHAP 方向一致率 CAR（频率端 vs 严重度端）
fr_cf = pd.read_csv(REF / "fr_05_shap_consistency_freq.csv")["符号一致"].mean() * 100
fr_cs = pd.read_csv(REF / "fr_05_shap_consistency_sev.csv")["符号一致"].mean() * 100
xc = np.arange(2)
axes[1, 1].bar(xc - 0.18, [fr_cf, car_f], 0.34, label="频率端（LGB vs Poisson GLM）", color="#2166AC", alpha=0.85)
axes[1, 1].bar(xc + 0.18, [fr_cs, car_s], 0.34, label="严重度端（LGB vs Gamma GLM）", color="#FF7F00", alpha=0.85)
for i, (vf, vs) in enumerate([(fr_cf, fr_cs), (car_f, car_s)]):
    axes[1, 1].text(i - 0.18, vf + 2, f"{vf:.0f}%", ha="center", fontsize=9, fontweight="bold")
    axes[1, 1].text(i + 0.18, vs + 2, f"{vs:.0f}%", ha="center", fontsize=9, fontweight="bold")
axes[1, 1].set_xticks(xc)
axes[1, 1].set_xticklabels(["法国 freMTPL2\n(N=677,991)", "比利时 beMTPL97\n(N=163,212)"])
axes[1, 1].set_ylim(0, 118)
axes[1, 1].set_ylabel("连续特征符号一致率 CAR (%)")
axes[1, 1].set_title("(d) 跨国对称口径 SHAP 先验一致率对比")
axes[1, 1].legend(fontsize=8, frameon=False, loc="upper right")
axes[1, 1].grid(axis="y", alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig_cross_country_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n[4] ✓ 已保存 300 DPI 跨国对比图：{FIG_DIR / 'fig_cross_country_comparison.png'}")
print("✓ 04_be_shap_and_eval.py 完成")
