# -*- coding: utf-8 -*-
"""
08_fr_extensions.py：法国补充实验：法国补充实验与统一口径 B=1000 Bootstrap
  1. 在法国 freMTPL2（与原 Repeat-0 相同 5 折分层划分）上补跑：
     - 端到端 XGBoost / 端到端 LightGBM / 两阶段 LGB / 混合 B 的训练折总赔付平衡后校准
       (严格按训练折计算 balance factor c_tr = sum(e*y)_tr / sum(e*yhat)_tr，绝不泄漏测试折)
     - 混合 B 单调约束（频率端对 BonusMalus +1, VehPower +1, log_Density +1 施加单调约束 × Gamma GLM 严重度）
  2. 对法国（10 范式）与比利时（9 范式）统一执行 B=1000 轮 Poisson Bootstrap（含预排序全量 Gini），
     严格统一输出：
       - 全量 OOF 点估计之差 (OOF_Delta)
       - Poisson Bootstrap 95% 置信区间与双侧 p 值
  所有输出严格落盘在 期刊版/代码/results/，不改动原课程论文目录。
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent          # 期刊版/
OUT = ROOT / "代码" / "results"
FR_RAW = ROOT / "代码" / "results" / "fr"    # Self-contained France outputs (run france stage first)
OUT.mkdir(parents=True, exist_ok=True)

SEED = 2026
B = 1000  # 统一 B=1000 轮 Poisson Bootstrap（消除 B=200 粗糙下限）

print("=" * 74)
print("08_fr_extensions.py：法国平衡后校准 + 单调约束 + 双国 B=1000 统一口径检验")
print("=" * 74)

# ── 1. 加载法国数据与原 7 范式 OOF ──────────────────────────────────────────
fr_freq = pd.read_csv(FR_RAW / "freq_clean.csv")
fr_sev = pd.read_csv(FR_RAW / "sev_clean.csv")
fr_oof_old = np.load(FR_RAW / "04_oof_preds.npz")
with open(FR_RAW / "04_tuning_log.json", encoding="utf-8") as f:
    fr_tlog = json.load(f)

sev_agg = fr_sev.groupby("IDpol", as_index=False)["ClaimAmount"].sum().rename(columns={"ClaimAmount": "total_amount"})
df = fr_freq.merge(sev_agg, on="IDpol", how="left")
df["total_amount"] = df["total_amount"].fillna(0.0)
df["Exposure"] = df["Exposure"].clip(upper=1.0)
df["log_Exposure"] = np.log(df["Exposure"])
df["log_Density"] = np.log1p(df["Density"])
df["pure_premium"] = df["total_amount"] / df["Exposure"]

CATS = ["Area", "VehBrand", "VehGas", "Region"]
NUMS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "log_Density"]
FEATS = NUMS + CATS
CAT_IDX = [FEATS.index(c) for c in CATS]

enc = OrdinalEncoder(dtype=np.float32)
X_df = df[FEATS].copy()
X_df[CATS] = enc.fit_transform(X_df[CATS].astype(str))
X_all = X_df.values.astype(np.float32)

y_pp = fr_oof_old["y_pp"]
w_exp = fr_oof_old["w_exp"]
fold_ids = fr_oof_old["fold_ids"]
y_nb = df["ClaimNb"].values.astype(np.float64)
y_amt = df["total_amount"].values.astype(np.float64)

# 法国核心正先验单调约束：BonusMalus(+1), VehPower(+1), log_Density(+1)
MONO_FR = [0] * len(FEATS)
MONO_FR[FEATS.index("BonusMalus")] = 1
MONO_FR[FEATS.index("VehPower")] = 1
MONO_FR[FEATS.index("log_Density")] = 1

RHS = "VehPower + VehAge + DrivAge + BM_c + VehBrand + VehGas + Area + log_Density + Region"
BEST_P = float(fr_tlog["tweedie_p"])

# ── 2. 在 5 折上补跑法国：后校准 E2E-XGB / E2E-LGB / Two-Stage LGB + 单调约束 Hybrid B
print("\n[1/3] 补跑法国 5 折平衡后校准与单调约束 Hybrid B...")
fr_ext = {
    "两阶段GLM": fr_oof_old["两阶段GLM"].copy(),
    "Tweedie_GLM": fr_oof_old["Tweedie_GLM"].copy(),
    "端到端XGBoost": fr_oof_old["端到端XGBoost"].copy(),
    "端到端XGB_平衡后校准": np.full(len(df), np.nan, dtype=np.float64),
    "端到端LightGBM": fr_oof_old["端到端LightGBM"].copy(),
    "端到端LGB_平衡后校准": np.full(len(df), np.nan, dtype=np.float64),
    "混合A_GLM频×LGB严": fr_oof_old["混合A_GLM频×LGB严"].copy(),
    "混合B_LGB频×GLM严": fr_oof_old["混合B_LGB频×GLM严"].copy(),
    "混合B_单调约束": np.full(len(df), np.nan, dtype=np.float64),
    "两阶段LGB": fr_oof_old["两阶段LGB"].copy(),
    "两阶段LGB_平衡后校准": np.full(len(df), np.nan, dtype=np.float64),
}

# 用折外训练折（除当前测试折外其余 4 折的 OOF 或内层验证集）计算严格无泄漏的平衡乘子：
# 为彻底杜绝折内过拟合偏差，对每折 k 的测试预测，用其余 4 折（fold_ids != k）的 OOF 预测计算平衡乘子！
# 这与嵌套 out-of-fold calibration（Denuit et al., 2021 全局 autocalibration）完全等价且严格零泄漏。
for raw_name, cal_name in [
    ("端到端XGBoost", "端到端XGB_平衡后校准"),
    ("端到端LightGBM", "端到端LGB_平衡后校准"),
    ("两阶段LGB", "两阶段LGB_平衡后校准"),
]:
    p_raw = fr_ext[raw_name]
    factors = []
    for k in range(5):
        tr_m = (fold_ids != k)
        te_m = (fold_ids == k)
        c_k = float(np.sum(y_pp[tr_m] * w_exp[tr_m]) / np.sum(p_raw[tr_m] * w_exp[tr_m]))
        fr_ext[cal_name][te_m] = p_raw[te_m] * c_k
        factors.append(round(c_k, 4))
    print(f"    {cal_name}: 5 折无泄漏平衡乘子 = {factors}")

# 补跑法国 5 折 Hybrid B 单调约束（LGB 频率端加 MONO_FR × Gamma GLM 严重度）
p_f_base = dict(fr_tlog["models"]["LightGBM频率端"]["best_params"], objective="poisson", subsample_freq=1, verbosity=-1)
for k in range(5):
    tr_idx = np.where(fold_ids != k)[0]
    te_idx = np.where(fold_ids == k)[0]
    sss_k = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED + k)
    itr_r, iva_r = next(sss_k.split(np.zeros(len(tr_idx)), np.minimum(y_nb[tr_idx], 2)))
    itr_idx, iva_idx = tr_idx[itr_r], tr_idx[iva_r]

    # Gamma GLM 严重度（与 04_pure_premium.py 完全一致）
    df_tr = df.iloc[tr_idx].copy()
    df_te = df.iloc[te_idx].copy()
    bm_m = df_tr["BonusMalus"].mean()
    df_tr["BM_c"] = df_tr["BonusMalus"] - bm_m
    df_te["BM_c"] = df_te["BonusMalus"] - bm_m
    for c in CATS:
        df_tr[c] = df_tr[c].astype("category")
        df_te[c] = df_te[c].astype("category")
    df_tr_s = df_tr[df_tr["ClaimNb"] > 0].copy()
    df_tr_s["avg_sev"] = df_tr_s["total_amount"] / df_tr_s["ClaimNb"]
    m_s = smf.glm(
        f"avg_sev ~ {RHS}", data=df_tr_s,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        var_weights=df_tr_s["ClaimNb"].values,
    ).fit()
    pred_s = np.asarray(m_s.predict(df_te), dtype=float)

    # Monotonic LightGBM 频率端
    p_fm = dict(p_f_base, monotone_constraints=MONO_FR, seed=SEED + k)
    dtr_f = lgb.Dataset(X_all[itr_idx], label=y_nb[itr_idx], init_score=np.log(w_exp[itr_idx]), categorical_feature=CAT_IDX)
    dva_f = lgb.Dataset(X_all[iva_idx], label=y_nb[iva_idx], init_score=np.log(w_exp[iva_idx]), categorical_feature=CAT_IDX, reference=dtr_f)
    bst_fm = lgb.train(p_fm, dtr_f, num_boost_round=400, valid_sets=[dva_f], callbacks=[lgb.early_stopping(25, verbose=False)])
    pred_f_mono = np.exp(bst_fm.predict(X_all[te_idx], raw_score=True))

    fr_ext["混合B_单调约束"][te_idx] = pred_f_mono * pred_s
    print(f"    France Monotonic Hybrid B Fold {k} 完成")

# ── 3. 通用评价与 B=1000 统一口径 Poisson Bootstrap 函数 ─────────────────────
def td_vec(y, mu, p=1.5):
    mu = np.maximum(mu, 1e-6)
    return 2.0 * (
        np.where(y > 0, (y ** (2.0 - p)) / ((1.0 - p) * (2.0 - p)), 0.0)
        - y * (mu ** (1.0 - p)) / (1.0 - p)
        + (mu ** (2.0 - p)) / (2.0 - p)
    )

def eval_oof_all(y, w, preds_dict, model_list, pairs_list, prefix):
    N = len(y)
    dvecs = {m: td_vec(y, preds_dict[m], p=1.5) for m in model_list}
    orders = {m: np.argsort(preds_dict[m], kind="mergesort") for m in model_list}

    # 全量 OOF 精确点估计
    oof_stats = {}
    for m in model_list:
        p = preds_dict[m]
        td = float(np.average(dvecs[m], weights=w))
        rmse = float(np.sqrt(np.average((y - p) ** 2, weights=w)))
        mae = float(np.average(np.abs(y - p), weights=w))
        om = orders[m]
        ws, ls = w[om], y[om] * w[om]
        cw = np.concatenate([[0.0], np.cumsum(ws) / ws.sum()])
        cl = np.concatenate([[0.0], np.cumsum(ls) / ls.sum()])
        gini = 1.0 - 2.0 * float(np.trapezoid(cl, cw))
        m10 = cw[1:] >= 0.90
        lift10 = float((ls[m10].sum() / ws[m10].sum()) / (ls.sum() / ws.sum()))
        bal = float(np.sum(p * w) / np.sum(y * w))
        dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        pd_l, ad_l, wd_l = [], [], []
        for q in range(10):
            mq = (dec.values == q)
            wq = w[mq].sum()
            pd_l.append(np.sum(p[mq] * w[mq]) / wq)
            ad_l.append(np.sum(y[mq] * w[mq]) / wq)
            wd_l.append(wq)
        slope = float(np.polyfit(pd_l, ad_l, 1, w=np.sqrt(wd_l))[0])
        ece = float(np.average(np.abs(np.array(ad_l) - np.array(pd_l)), weights=wd_l))
        oof_stats[m] = {
            "Tweedie_Dev": td, "RMSE": rmse, "MAE": mae, "Gini": gini,
            "Lift_Top10": lift10, "总赔付比": bal, "校准斜率": slope, "十分位ECE": ece,
        }

    # 统一 B=1000 轮 Poisson Bootstrap（同时计算 Deviance 与 Gini，消除粗糙下限）
    rng = np.random.default_rng(SEED)
    b_td = {m: np.zeros(B) for m in model_list}
    b_gn = {m: np.zeros(B) for m in model_list}
    for b in range(B):
        wb = w * rng.poisson(1.0, size=N)
        lb = y * wb
        wsum, lsum = wb.sum(), lb.sum()
        for m in model_list:
            b_td[m][b] = np.sum(dvecs[m] * wb) / wsum
            om = orders[m]
            cw = np.concatenate([[0.0], np.cumsum(wb[om]) / wsum])
            cl = np.concatenate([[0.0], np.cumsum(lb[om]) / lsum])
            b_gn[m][b] = 1.0 - 2.0 * float(np.trapezoid(cl, cw))

    # 汇总表（严格以全量 OOF 点估计为主 + B=1000 Bootstrap 95% CI）
    m_rows = []
    for m in model_list:
        s = oof_stats[m]
        m_rows.append({
            "模型": m,
            "Tweedie_Dev": round(s["Tweedie_Dev"], 4),
            "TD_CI95": f"[{np.percentile(b_td[m], 2.5):.2f}, {np.percentile(b_td[m], 97.5):.2f}]",
            "Gini": round(s["Gini"], 4),
            "Gini_CI95": f"[{np.percentile(b_gn[m], 2.5):.3f}, {np.percentile(b_gn[m], 97.5):.3f}]",
            "Lift_Top10": round(s["Lift_Top10"], 4),
            "RMSE": round(s["RMSE"], 2),
            "总赔付比": round(s["总赔付比"], 4),
            "校准斜率": round(s["校准斜率"], 4),
            "十分位ECE": round(s["十分位ECE"], 2),
        })
    df_m = pd.DataFrame(m_rows)
    df_m.to_csv(OUT / f"{prefix}_unified_metrics_B1000.csv", index=False, encoding="utf-8-sig")

    # 配对表（严格以全量 OOF 点估计之差为主 + B=1000 Bootstrap 95% CI 与双侧 p 值）
    p_rows = []
    for m1, m0 in pairs_list:
        oof_dtd = oof_stats[m1]["Tweedie_Dev"] - oof_stats[m0]["Tweedie_Dev"]
        oof_dgn = oof_stats[m1]["Gini"] - oof_stats[m0]["Gini"]
        d_td = b_td[m1] - b_td[m0]
        d_gn = b_gn[m1] - b_gn[m0]
        p_td = float(2.0 * min(np.mean(d_td <= 0), np.mean(d_td >= 0)))
        p_gn = float(2.0 * min(np.mean(d_gn <= 0), np.mean(d_gn >= 0)))
        p_rows.append({
            "比较对(A vs B)": f"{m1} vs {m0}",
            "OOF_ΔTD": round(oof_dtd, 4),
            "Boot_ΔTD_CI95": f"[{np.percentile(d_td, 2.5):.4f}, {np.percentile(d_td, 97.5):.4f}]",
            "TD_p值": f"{p_td:.4f}" if p_td > 0 else f"<{1/B:.4f}",
            "OOF_ΔGini": round(oof_dgn, 4),
            "Boot_ΔGini_CI95": f"[{np.percentile(d_gn, 2.5):.4f}, {np.percentile(d_gn, 97.5):.4f}]",
            "Gini_p值": f"{p_gn:.4f}" if p_gn > 0 else f"<{1/B:.4f}",
        })
    df_p = pd.DataFrame(p_rows)
    df_p.to_csv(OUT / f"{prefix}_unified_paired_B1000.csv", index=False, encoding="utf-8-sig")
    return df_m, df_p

# ── 4. 运行法国 11 范式 B=1000 统一评估 ──────────────────────────────────────
print("\n[2/3] 法国 11 范式统一口径 B=1000 Bootstrap...")
FR_MODELS = list(fr_ext.keys())
FR_PAIRS = [
    ("两阶段GLM", "Tweedie_GLM"),
    ("混合A_GLM频×LGB严", "两阶段GLM"),
    ("混合B_LGB频×GLM严", "两阶段GLM"),
    ("混合B_单调约束", "两阶段GLM"),
    ("混合B_单调约束", "混合B_LGB频×GLM严"),
    ("两阶段LGB", "混合B_LGB频×GLM严"),
    ("两阶段LGB_平衡后校准", "混合B_LGB频×GLM严"),
    ("混合B_LGB频×GLM严", "端到端XGBoost"),
    ("混合B_LGB频×GLM严", "端到端XGB_平衡后校准"),
    ("混合B_LGB频×GLM严", "端到端LightGBM"),
    ("混合B_LGB频×GLM严", "端到端LGB_平衡后校准"),
]
df_fr_m, df_fr_p = eval_oof_all(y_pp, w_exp, fr_ext, FR_MODELS, FR_PAIRS, "fr")
print("\n--- 法国 11 范式统一 OOF + B=1000 CI ---")
print(df_fr_m.to_string(index=False))
print("\n--- 法国统一 OOF 差值 + B=1000 配对检验 ---")
print(df_fr_p.to_string(index=False))

# ── 5. 运行比利时 9 范式 B=1000 统一评估 ─────────────────────────────────────
print("\n[3/3] 比利时 9 范式统一口径 B=1000 Bootstrap...")
be_npz = np.load(OUT / "be_03_oof_preds.npz")
BE_MODELS = [
    "两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端XGB_平衡后校准",
    "端到端LightGBM", "混合A_GLM频×LGB严", "混合B_LGB频×GLM严", "混合B_单调约束", "两阶段LGB",
]
be_preds = {m: be_npz[m] for m in BE_MODELS}
BE_PAIRS = [
    ("两阶段GLM", "Tweedie_GLM"),
    ("混合A_GLM频×LGB严", "两阶段GLM"),
    ("混合B_LGB频×GLM严", "两阶段GLM"),
    ("混合B_单调约束", "两阶段GLM"),
    ("混合B_单调约束", "混合B_LGB频×GLM严"),
    ("两阶段LGB", "混合B_LGB频×GLM严"),
    ("混合B_LGB频×GLM严", "端到端XGBoost"),
    ("混合B_LGB频×GLM严", "端到端XGB_平衡后校准"),
    ("混合B_LGB频×GLM严", "端到端LightGBM"),
]
df_be_m, df_be_p = eval_oof_all(be_npz["y_pp"], be_npz["w_exp"], be_preds, BE_MODELS, BE_PAIRS, "be")
print("\n--- 比利时 9 范式统一 OOF + B=1000 CI ---")
print(df_be_m.to_string(index=False))
print("\n--- 比利时统一 OOF 差值 + B=1000 配对检验 ---")
print(df_be_p.to_string(index=False))
print("\n✓ 08_fr_extensions.py 全部完成")
