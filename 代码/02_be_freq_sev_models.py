# -*- coding: utf-8 -*-
"""
02_be_freq_sev_models.py：比利时 beMTPL97 频率端与严重度端统计建模与诊断
   频率端：Poisson GLM -> 过离散检验（Pearson χ²/df + CT 无截距回归）-> Quasi-Poisson -> Profile NB2 + LRT -> Vuong
   严重度端：Gamma GLM（log 链接, var_weights=nclaims）vs 对数正态 WLS（Jensen 近似校正）+ 独立性 Spearman 检验
"""
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import gammaln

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
FIG_DIR = ROOT / "论文编写" / "图表"
SEED = 2026
RNG = np.random.default_rng(SEED)

print("=" * 72)
print("02_be_freq_sev_models.py：比利时 beMTPL97 频率端与严重度端统计推断")
print("=" * 72)

df = pd.read_csv(OUT / "be_clean.csv")
df["log_expo"] = np.log(df["expo"])
df["bm_c"] = df["bm"] - df["bm"].mean()
for c in ["coverage", "sex", "fuel", "use", "fleet", "region_be"]:
    df[c] = df[c].astype("category")

RHS = "ageph + bm_c + power + agec + long + lat + coverage + sex + fuel + use + fleet + region_be"

# ── A. 频率端 ─────────────────────────────────────────────────────────────────
print("\n[A] 频率端：Poisson / Quasi-Poisson / NB2...")
m_pois = smf.glm(f"nclaims ~ {RHS}", data=df, family=sm.families.Poisson(), offset=df["log_expo"]).fit()
y = df["nclaims"].values.astype(float)
mu = np.asarray(m_pois.mu, dtype=float)
phi = float(np.sum(m_pois.resid_pearson ** 2) / m_pois.df_resid)

z = ((y - mu) ** 2 - y) / np.maximum(mu, 1e-12)
ct_lin = sm.OLS(z, np.ones((len(z), 1))).fit()
ct_quad = sm.OLS(z, mu.reshape(-1, 1)).fit()

pois_tbl = m_pois.summary2().tables[1].copy()
qp_se = pois_tbl["Std.Err."] * np.sqrt(phi)
qp_z = pois_tbl["Coef."] / qp_se
qp_p = pd.Series(2 * stats.norm.sf(np.abs(qp_z)), index=pois_tbl.index)
n_sig_pois = int((pois_tbl["P>|z|"].iloc[1:] < 0.05).sum())
n_sig_qp = int((qp_p.iloc[1:] < 0.05).sum())

def nb2_llf(y_vec, mu_vec, alpha):
    r = 1.0 / alpha
    return float(np.sum(
        gammaln(y_vec + r) - gammaln(r) - gammaln(y_vec + 1.0)
        + r * np.log(r / (r + mu_vec)) + y_vec * np.log(mu_vec / (r + mu_vec))
    ))

best_a, best_ll, best_m = None, -np.inf, None
for a in [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]:
    mt = smf.glm(f"nclaims ~ {RHS}", data=df, family=sm.families.NegativeBinomial(alpha=a), offset=df["log_expo"]).fit()
    ll = nb2_llf(y, np.asarray(mt.mu), a)
    if ll > best_ll:
        best_a, best_ll, best_m = a, ll, mt

for a in np.linspace(max(0.02, best_a - 0.15), best_a + 0.15, 7):
    mt = smf.glm(f"nclaims ~ {RHS}", data=df, family=sm.families.NegativeBinomial(alpha=float(a)), offset=df["log_expo"]).fit()
    ll = nb2_llf(y, np.asarray(mt.mu), float(a))
    if ll > best_ll:
        best_a, best_ll, best_m = float(a), ll, mt

m_nb = best_m
k_p = len(m_nb.params) + 1
nb_aic = -2 * best_ll + 2 * k_p
nb_bic = -2 * best_ll + k_p * np.log(len(df))
lrt_stat = 2 * (best_ll - m_pois.llf)
lrt_p = float(stats.chi2.sf(lrt_stat, df=1))
nb_tbl = m_nb.summary2().tables[1].copy()
n_sig_nb = int((nb_tbl["P>|z|"].iloc[1:] < 0.05).sum())

obs_zero = float((y == 0).mean())
pois_zero = float(np.exp(-mu).mean())
pi_est = max(0.0, (obs_zero - pois_zero) / (1.0 - pois_zero))
ll_pois_i = -mu + y * np.log(np.maximum(mu, 1e-12)) - gammaln(y + 1.0)
ll_zip_i = np.where(y == 0, np.log(pi_est + (1.0 - pi_est) * np.exp(-mu)), np.log(max(1.0 - pi_est, 1e-12)) + ll_pois_i)
diff_i = ll_zip_i - ll_pois_i
vuong_stat = float(diff_i.mean() / (diff_i.std(ddof=1) / np.sqrt(len(y))))

print(f"    Pearson χ²/df={phi:.4f} (√φ={np.sqrt(phi):.4f})")
print(f"    CT-NB1: c={ct_lin.params[0]:.4f} (t={ct_lin.tvalues[0]:.2f}, p={ct_lin.pvalues[0]:.3e})")
print(f"    CT-NB2: α={ct_quad.params[0]:.4f} (t={ct_quad.tvalues[0]:.2f}, p={ct_quad.pvalues[0]:.3e})")
print(f"    NB2 Profile α={best_a:.4f}, LRT={lrt_stat:.2f} (p={lrt_p:.3e}), 显著项: Pois={n_sig_pois} -> QP={n_sig_qp} -> NB2={n_sig_nb}")
print(f"    Vuong(ZIP vs Pois)={vuong_stat:.4f}, π̂={pi_est:.4f}")

freq_sum = pd.DataFrame([
    {"模型": "Poisson GLM", "AIC": round(m_pois.aic, 2), "BIC": round(m_pois.bic_llf, 2), "LLF": round(m_pois.llf, 2),
     "Deviance": round(m_pois.deviance, 2), "尺度或离散参数": 1.0, "显著项数": n_sig_pois, "LRT_vs_Pois": np.nan},
    {"模型": "Quasi-Poisson GLM", "AIC": np.nan, "BIC": np.nan, "LLF": round(m_pois.llf, 2),
     "Deviance": round(m_pois.deviance, 2), "尺度或离散参数": round(phi, 4), "显著项数": n_sig_qp, "LRT_vs_Pois": np.nan},
    {"模型": "负二项 GLM (NB2)", "AIC": round(nb_aic, 2), "BIC": round(nb_bic, 2), "LLF": round(best_ll, 2),
     "Deviance": round(m_nb.deviance, 2), "尺度或离散参数": round(best_a, 4), "显著项数": n_sig_nb, "LRT_vs_Pois": round(lrt_stat, 2)},
])
freq_sum.to_csv(OUT / "be_02_freq_fit_summary.csv", index=False, encoding="utf-8-sig")

pd.DataFrame({
    "Pois_Coef": pois_tbl["Coef."], "Pois_SE": pois_tbl["Std.Err."], "Pois_p": pois_tbl["P>|z|"],
    "QP_SE": qp_se, "QP_p": qp_p,
    "NB2_Coef": nb_tbl["Coef."], "NB2_SE": nb_tbl["Std.Err."], "NB2_p": nb_tbl["P>|z|"],
}).to_csv(OUT / "be_02_freq_coef_table.csv", encoding="utf-8-sig")

# ── B. 严重度端 ───────────────────────────────────────────────────────────────
print("\n[B] 严重度端：Gamma GLM vs 对数正态 WLS...")
pos = df[df["nclaims"] > 0].copy()
pos["avg_sev"] = pos["amount"] / pos["nclaims"]
pos["log_avg_sev"] = np.log(pos["avg_sev"])

r_ind, p_ind = stats.spearmanr(pos["nclaims"].values, pos["avg_sev"].values)
pct_single = float((pos["nclaims"] == 1).mean() * 100)
print(f"    独立性检验：nclaims vs avg_sev Spearman r={r_ind:.4f} (p={p_ind:.3e}), 单次索赔保单占比={pct_single:.2f}%")

m_gamma = smf.glm(
    f"avg_sev ~ {RHS}", data=pos,
    family=sm.families.Gamma(link=sm.families.links.Log()),
    var_weights=pos["nclaims"].values,
).fit()
m_lnorm = smf.wls(f"log_avg_sev ~ {RHS}", data=pos, weights=pos["nclaims"].values).fit()

y_s = pos["avg_sev"].values
w_s = pos["nclaims"].values
mu_g = np.asarray(m_gamma.mu, dtype=float)
sig2 = float(m_lnorm.scale)
mu_l = np.exp(np.asarray(m_lnorm.fittedvalues, dtype=float) + 0.5 * sig2)

def g_dev(y, m, w):
    m = np.maximum(m, 1e-6)
    return float(np.average(2.0 * ((y - m) / m - np.log(y / m)), weights=w))

gd_g, gd_l = g_dev(y_s, mu_g, w_s), g_dev(y_s, mu_l, w_s)
rmse_g = float(np.sqrt(np.average((y_s - mu_g) ** 2, weights=w_s)))
rmse_l = float(np.sqrt(np.average((y_s - mu_l) ** 2, weights=w_s)))
mae_g = float(np.average(np.abs(y_s - mu_g), weights=w_s))
mae_l = float(np.average(np.abs(y_s - mu_l), weights=w_s))
jb_s, jb_p, sk, kt = sm.stats.jarque_bera(m_lnorm.resid)

sev_sum = pd.DataFrame([
    {"模型": "Gamma GLM (log, var_weights)", "Gamma偏差": round(gd_g, 4), "加权RMSE": round(rmse_g, 2),
     "加权MAE": round(mae_g, 2), "离散或尺度参数": round(float(m_gamma.scale), 4), "形状或R2": round(float(1.0 / m_gamma.scale), 4)},
    {"模型": "对数正态 WLS (Jensen近似校正)", "Gamma偏差": round(gd_l, 4), "加权RMSE": round(rmse_l, 2),
     "加权MAE": round(mae_l, 2), "离散或尺度参数": round(float(np.sqrt(sig2)), 4), "形状或R2": round(float(m_lnorm.rsquared), 4)},
])
sev_sum.to_csv(OUT / "be_02_sev_fit_summary.csv", index=False, encoding="utf-8-sig")
print(sev_sum.to_string(index=False))

g_tbl = m_gamma.summary2().tables[1]
l_tbl = m_lnorm.summary2().tables[1]
pd.DataFrame({
    "Gamma_Coef": g_tbl["Coef."], "Gamma_SE": g_tbl["Std.Err."], "Gamma_p": g_tbl["P>|z|"],
    "LogNorm_Coef": l_tbl["Coef."], "LogNorm_SE": l_tbl["Std.Err."], "LogNorm_p": l_tbl["P>|t|"],
}).to_csv(OUT / "be_02_sev_coef_table.csv", encoding="utf-8-sig")

diag_txt = (
    f"比利时 beMTPL97 频率与严重度诊断报告\n"
    f"  频率端：N={len(df):,}, Pearson χ²/df={phi:.4f}, CT-NB1 c={ct_lin.params[0]:.4f} (p={ct_lin.pvalues[0]:.3e}), "
    f"CT-NB2 α={ct_quad.params[0]:.4f} (p={ct_quad.pvalues[0]:.3e}), NB2 α={best_a:.4f}, LRT={lrt_stat:.2f} (p={lrt_p:.3e}), "
    f"Vuong={vuong_stat:.4f}, π̂={pi_est:.4f}\n"
    f"  显著项数：Poisson={n_sig_pois}, Quasi-Poisson={n_sig_qp}, NB2={n_sig_nb}\n"
    f"  严重度端：N_pos={len(pos):,}, 独立性 Spearman r={r_ind:.4f} (p={p_ind:.3e}), 单次索赔占比={pct_single:.2f}%\n"
    f"  Gamma GLM: φ={m_gamma.scale:.4f}, ν={1/m_gamma.scale:.4f}, GammaDev={gd_g:.4f}, RMSE={rmse_g:.2f}\n"
    f"  LogNorm WLS: σ={np.sqrt(sig2):.4f}, R²={m_lnorm.rsquared:.4f}, GammaDev={gd_l:.4f}, RMSE={rmse_l:.2f}, JB={jb_s:.1f} (偏度={sk:.3f}, 峰度={kt:.3f})\n"
)
(OUT / "be_02_diagnostics.txt").write_text(diag_txt, encoding="utf-8")
print("✓ 02_be_freq_sev_models.py 完成")
