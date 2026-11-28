# -*- coding: utf-8 -*-
"""
03_be_pure_premium_and_monotone.py：比利时 beMTPL97 9 类范式纯保费对比（含混合架构、单调约束与组合平衡后校准）
   范式：
     1. 两阶段GLM（Poisson GLM 频率 × Gamma GLM 严重度）
     2. Tweedie_GLM（最优 p）
     3. 端到端XGBoost（Tweedie，Optuna 调参）
     4. 端到端LightGBM（Tweedie，Optuna 调参）
     5. 混合A_GLM频×LGB严
     6. 混合B_LGB频×GLM严
     7. 两阶段LGB
     8. 混合B_单调约束（频率端对 bm 与 power 施加 +1 单调约束 × Gamma GLM 严重度）
     9. 端到端XGB_平衡后校准（在训练折估计总赔付平衡乘子后应用于测试折，检验校准后与混合B的差异）
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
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
N_TRIALS = 12

print("=" * 72)
print("03_be_pure_premium_and_monotone.py：比利时 9 类范式纯保费对比")
print("=" * 72)

df = pd.read_csv(OUT / "be_clean.csv")
fold_ids = np.load(OUT / "be_00_sample_splits.npz")["fold_matrix"][0]
df["log_expo"] = np.log(df["expo"])

CATS = ["coverage", "sex", "fuel", "use", "fleet", "region_be"]
NUMS = ["ageph", "bm", "power", "agec", "long", "lat"]
FEATS = NUMS + CATS
CAT_IDX = [FEATS.index(c) for c in CATS]

enc = OrdinalEncoder(dtype=np.float32)
X_df = df[FEATS].copy()
X_df[CATS] = enc.fit_transform(X_df[CATS].astype(str))
X_all = X_df.values.astype(np.float32)

y_pp = df["pure_premium"].values.astype(np.float64)
y_nb = df["nclaims"].values.astype(np.float64)
y_amt = df["amount"].values.astype(np.float64)
w_exp = df["expo"].values.astype(np.float64)

# 单调约束向量：仅对精算先验明确为正的 bm(+1) 与 power(+1) 施加单调递增约束，其余 0
MONO = [0] * len(FEATS)
MONO[FEATS.index("bm")] = 1
MONO[FEATS.index("power")] = 1

def tweedie_deviance(y, mu, w, p=1.5):
    mu = np.maximum(mu, 1e-6)
    d = 2.0 * (
        np.where(y > 0, (y ** (2.0 - p)) / ((1.0 - p) * (2.0 - p)), 0.0)
        - y * (mu ** (1.0 - p)) / (1.0 - p)
        + (mu ** (2.0 - p)) / (2.0 - p)
    )
    return float(np.average(d, weights=w))

def poisson_deviance(y_cnt, mu_cnt):
    mu_cnt = np.maximum(mu_cnt, 1e-9)
    d = 2.0 * (np.where(y_cnt > 0, y_cnt * np.log(y_cnt / mu_cnt), 0.0) - (y_cnt - mu_cnt))
    return float(np.mean(d))

def gamma_deviance(y, mu, w):
    mu = np.maximum(mu, 1e-6)
    return float(np.average(2.0 * ((y - mu) / mu - np.log(y / mu)), weights=w))

def insurance_gini(y_true, y_pred, w):
    order = np.argsort(y_pred, kind="mergesort")
    w_s = w[order]
    l_s = y_true[order] * w_s
    cw = np.concatenate([[0.0], np.cumsum(w_s) / np.sum(w_s)])
    cl = np.concatenate([[0.0], np.cumsum(l_s) / np.sum(l_s)])
    return 1.0 - 2.0 * float(np.trapezoid(cl, cw))

def lift_top_q(y_true, y_pred, w, q=0.10):
    order = np.argsort(y_pred)[::-1]
    cw = np.cumsum(w[order]) / np.sum(w)
    mask = cw <= q
    if mask.sum() == 0:
        mask[0] = True
    idx = order[mask]
    return float((np.sum(y_true[idx] * w[idx]) / np.sum(w[idx])) / (np.sum(y_true * w) / np.sum(w)))

def calibration_metrics(y_true, y_pred, w):
    ratio = float(np.sum(y_pred * w) / np.sum(y_true * w))
    dec = pd.qcut(pd.Series(y_pred).rank(method="first"), 10, labels=False)
    p_d, a_d, w_d = [], [], []
    for k in range(10):
        m = (dec.values == k)
        wk = np.sum(w[m])
        p_d.append(np.sum(y_pred[m] * w[m]) / wk)
        a_d.append(np.sum(y_true[m] * w[m]) / wk)
        w_d.append(wk)
    p_d, a_d, w_d = np.array(p_d), np.array(a_d), np.array(w_d)
    slope = float(np.polyfit(p_d, a_d, 1, w=np.sqrt(w_d))[0])
    ece = float(np.average(np.abs(a_d - p_d), weights=w_d))
    return ratio, slope, ece

# ── Step A: Tweedie p 网格选优 ────────────────────────────────────────────────
print("\n[Step A] Tweedie GLM 方差幂 p 网格选优（1.1–1.9）...")
tr0_idx = np.where(fold_ids != 0)[0]
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
sub_tr_r, sub_va_r = next(sss.split(np.zeros(len(tr0_idx)), np.minimum(y_nb[tr0_idx], 2)))
sub_tr, sub_va = tr0_idx[sub_tr_r], tr0_idx[sub_va_r]

df_sub_tr = df.iloc[sub_tr].copy()
df_sub_va = df.iloc[sub_va].copy()
bm0 = df_sub_tr["bm"].mean()
df_sub_tr["bm_c"] = df_sub_tr["bm"] - bm0
df_sub_va["bm_c"] = df_sub_va["bm"] - bm0
for c in CATS:
    df_sub_tr[c] = df_sub_tr[c].astype("category")
    df_sub_va[c] = df_sub_va[c].astype("category")

RHS = "ageph + bm_c + power + agec + long + lat + coverage + sex + fuel + use + fleet + region_be"
p_rows = []
for pv in [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9]:
    mt = smf.glm(
        f"pure_premium ~ {RHS}", data=df_sub_tr,
        family=sm.families.Tweedie(var_power=pv, link=sm.families.links.Log()),
        var_weights=df_sub_tr["expo"].values,
    ).fit()
    pred_v = np.asarray(mt.predict(df_sub_va), dtype=float)
    dev_v = tweedie_deviance(y_pp[sub_va], pred_v, w_exp[sub_va], p=1.5)
    g_v = insurance_gini(y_pp[sub_va], pred_v, w_exp[sub_va])
    p_rows.append({"var_power_p": pv, "val_TweedieDev_p15": round(dev_v, 4), "val_Gini": round(g_v, 4)})
    print(f"    p={pv:.1f}  val_Dev(p=1.5)={dev_v:.4f}  val_Gini={g_v:.4f}")

df_pg = pd.DataFrame(p_rows)
df_pg.to_csv(OUT / "be_03_tweedie_p_grid.csv", index=False, encoding="utf-8-sig")
BEST_P = float(df_pg.loc[df_pg["val_TweedieDev_p15"].idxmin(), "var_power_p"])
print(f"    → 选定最优 Tweedie var_power p = {BEST_P}")

# ── Step B: 同等预算 Optuna 调参（12 trials / 模型）───────────────────────────
print(f"\n[Step B] 同等预算 Optuna 调参（每模型 {N_TRIALS} trials）...")
tlog = {"n_trials": N_TRIALS, "tweedie_p": BEST_P, "models": {}}

def obj_xgb(trial):
    p = {
        "objective": "reg:tweedie", "tweedie_variance_power": BEST_P,
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "eta": trial.suggest_float("eta", 0.02, 0.12, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 100.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        "tree_method": "hist", "seed": SEED, "verbosity": 0,
    }
    dtr = xgb.DMatrix(X_all[sub_tr], label=y_pp[sub_tr], weight=w_exp[sub_tr])
    dva = xgb.DMatrix(X_all[sub_va], label=y_pp[sub_va], weight=w_exp[sub_va])
    bst = xgb.train(p, dtr, num_boost_round=300, evals=[(dva, "va")], early_stopping_rounds=25, verbose_eval=False)
    return tweedie_deviance(y_pp[sub_va], bst.predict(dva), w_exp[sub_va], p=1.5)

st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st.optimize(obj_xgb, n_trials=N_TRIALS)
best_xgb = st.best_params
tlog["models"]["端到端XGBoost"] = {"best_params": best_xgb, "best_val_dev": round(st.best_value, 4)}
print(f"    端到端XGBoost val_dev={st.best_value:.4f}")

def obj_lgb_e2e(trial):
    p = {
        "objective": "tweedie", "tweedie_variance_power": BEST_P,
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0), "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        "seed": SEED, "verbosity": -1,
    }
    dtr = lgb.Dataset(X_all[sub_tr], label=y_pp[sub_tr], weight=w_exp[sub_tr], categorical_feature=CAT_IDX)
    dva = lgb.Dataset(X_all[sub_va], label=y_pp[sub_va], weight=w_exp[sub_va], categorical_feature=CAT_IDX, reference=dtr)
    bst = lgb.train(p, dtr, num_boost_round=300, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])
    return tweedie_deviance(y_pp[sub_va], bst.predict(X_all[sub_va]), w_exp[sub_va], p=1.5)

st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st.optimize(obj_lgb_e2e, n_trials=N_TRIALS)
best_lgb_e2e = st.best_params
tlog["models"]["端到端LightGBM"] = {"best_params": best_lgb_e2e, "best_val_dev": round(st.best_value, 4)}
print(f"    端到端LightGBM val_dev={st.best_value:.4f}")

def obj_lgb_freq(trial):
    p = {
        "objective": "poisson",
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0), "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        "seed": SEED, "verbosity": -1,
    }
    dtr = lgb.Dataset(X_all[sub_tr], label=y_nb[sub_tr], init_score=np.log(w_exp[sub_tr]), categorical_feature=CAT_IDX)
    dva = lgb.Dataset(X_all[sub_va], label=y_nb[sub_va], init_score=np.log(w_exp[sub_va]), categorical_feature=CAT_IDX, reference=dtr)
    bst = lgb.train(p, dtr, num_boost_round=350, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])
    mu_cnt = np.exp(bst.predict(X_all[sub_va], raw_score=True) + np.log(w_exp[sub_va]))
    return poisson_deviance(y_nb[sub_va], mu_cnt)

st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st.optimize(obj_lgb_freq, n_trials=N_TRIALS)
best_lgb_freq = st.best_params
tlog["models"]["LightGBM频率端"] = {"best_params": best_lgb_freq, "best_val_pois_dev": round(st.best_value, 5)}
print(f"    LightGBM频率端 val_pois_dev={st.best_value:.5f}")

sub_tr_pos = sub_tr[y_nb[sub_tr] > 0]
sub_va_pos = sub_va[y_nb[sub_va] > 0]
def obj_lgb_sev(trial):
    p = {
        "objective": "gamma",
        "num_leaves": trial.suggest_int("num_leaves", 7, 31),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0), "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 30, 300),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
        "seed": SEED, "verbosity": -1,
    }
    dtr = lgb.Dataset(X_all[sub_tr_pos], label=y_amt[sub_tr_pos] / y_nb[sub_tr_pos], weight=y_nb[sub_tr_pos], categorical_feature=CAT_IDX)
    dva = lgb.Dataset(X_all[sub_va_pos], label=y_amt[sub_va_pos] / y_nb[sub_va_pos], weight=y_nb[sub_va_pos], categorical_feature=CAT_IDX, reference=dtr)
    bst = lgb.train(p, dtr, num_boost_round=300, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])
    return gamma_deviance(y_amt[sub_va_pos] / y_nb[sub_va_pos], bst.predict(X_all[sub_va_pos]), y_nb[sub_va_pos])

st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st.optimize(obj_lgb_sev, n_trials=N_TRIALS)
best_lgb_sev = st.best_params
tlog["models"]["LightGBM严重度端"] = {"best_params": best_lgb_sev, "best_val_gamma_dev": round(st.best_value, 4)}
print(f"    LightGBM严重度端 val_gamma_dev={st.best_value:.4f}")

with open(OUT / "be_03_tuning_log.json", "w", encoding="utf-8") as f:
    json.dump(tlog, f, indent=2, ensure_ascii=False)

# ── Step C: 5 折分层 CV 评估 9 类范式 ─────────────────────────────────────────
print("\n[Step C] 5 折分层 CV 评估 9 类范式...")
MODELS = [
    "两阶段GLM",
    "Tweedie_GLM",
    "端到端XGBoost",
    "端到端XGB_平衡后校准",
    "端到端LightGBM",
    "混合A_GLM频×LGB严",
    "混合B_LGB频×GLM严",
    "混合B_单调约束",
    "两阶段LGB",
]
oof = {m: np.full(len(df), np.nan, dtype=np.float64) for m in MODELS}

for k in range(5):
    tr_idx = np.where(fold_ids != k)[0]
    te_idx = np.where(fold_ids == k)[0]
    sss_k = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED + k)
    itr_r, iva_r = next(sss_k.split(np.zeros(len(tr_idx)), np.minimum(y_nb[tr_idx], 2)))
    itr_idx, iva_idx = tr_idx[itr_r], tr_idx[iva_r]

    df_tr = df.iloc[tr_idx].copy()
    df_te = df.iloc[te_idx].copy()
    bm_m = df_tr["bm"].mean()
    df_tr["bm_c"] = df_tr["bm"] - bm_m
    df_te["bm_c"] = df_te["bm"] - bm_m
    for c in CATS:
        df_tr[c] = df_tr[c].astype("category")
        df_te[c] = df_te[c].astype("category")

    # (1) GLM 频率 & 严重度
    m_f_glm = smf.glm(f"nclaims ~ {RHS}", data=df_tr, family=sm.families.Poisson(), offset=df_tr["log_expo"]).fit()
    pred_f_glm = np.asarray(m_f_glm.predict(df_te), dtype=float)

    df_tr_s = df_tr[df_tr["nclaims"] > 0].copy()
    df_tr_s["avg_sev"] = df_tr_s["amount"] / df_tr_s["nclaims"]
    m_s_glm = smf.glm(
        f"avg_sev ~ {RHS}", data=df_tr_s,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        var_weights=df_tr_s["nclaims"].values,
    ).fit()
    pred_s_glm = np.asarray(m_s_glm.predict(df_te), dtype=float)
    oof["两阶段GLM"][te_idx] = pred_f_glm * pred_s_glm

    # (2) Tweedie GLM
    m_tw = smf.glm(
        f"pure_premium ~ {RHS}", data=df_tr,
        family=sm.families.Tweedie(var_power=BEST_P, link=sm.families.links.Log()),
        var_weights=df_tr["expo"].values,
    ).fit()
    oof["Tweedie_GLM"][te_idx] = np.asarray(m_tw.predict(df_te), dtype=float)

    # (3) 端到端 XGBoost + 训练折平衡乘子后校准
    p_xgb = dict(best_xgb, objective="reg:tweedie", tweedie_variance_power=BEST_P, tree_method="hist", seed=SEED + k, verbosity=0)
    bst_xgb = xgb.train(
        p_xgb, xgb.DMatrix(X_all[itr_idx], label=y_pp[itr_idx], weight=w_exp[itr_idx]),
        num_boost_round=400,
        evals=[(xgb.DMatrix(X_all[iva_idx], label=y_pp[iva_idx], weight=w_exp[iva_idx]), "va")],
        early_stopping_rounds=25, verbose_eval=False,
    )
    pred_xgb_te = bst_xgb.predict(xgb.DMatrix(X_all[te_idx]))
    oof["端到端XGBoost"][te_idx] = pred_xgb_te
    # 平衡乘子严格在训练折内层验证集/训练集上估计
    pred_xgb_tr = bst_xgb.predict(xgb.DMatrix(X_all[tr_idx]))
    bal_factor = float(np.sum(y_pp[tr_idx] * w_exp[tr_idx]) / np.sum(pred_xgb_tr * w_exp[tr_idx]))
    oof["端到端XGB_平衡后校准"][te_idx] = pred_xgb_te * bal_factor

    # (4) 端到端 LightGBM
    p_lgb = dict(best_lgb_e2e, objective="tweedie", tweedie_variance_power=BEST_P, subsample_freq=1, seed=SEED + k, verbosity=-1)
    dtr_e = lgb.Dataset(X_all[itr_idx], label=y_pp[itr_idx], weight=w_exp[itr_idx], categorical_feature=CAT_IDX)
    dva_e = lgb.Dataset(X_all[iva_idx], label=y_pp[iva_idx], weight=w_exp[iva_idx], categorical_feature=CAT_IDX, reference=dtr_e)
    bst_lgb = lgb.train(p_lgb, dtr_e, num_boost_round=400, valid_sets=[dva_e], callbacks=[lgb.early_stopping(25, verbose=False)])
    oof["端到端LightGBM"][te_idx] = bst_lgb.predict(X_all[te_idx])

    # (5) LightGBM 频率端（无约束 + 单调约束）
    p_f = dict(best_lgb_freq, objective="poisson", subsample_freq=1, seed=SEED + k, verbosity=-1)
    dtr_f = lgb.Dataset(X_all[itr_idx], label=y_nb[itr_idx], init_score=np.log(w_exp[itr_idx]), categorical_feature=CAT_IDX)
    dva_f = lgb.Dataset(X_all[iva_idx], label=y_nb[iva_idx], init_score=np.log(w_exp[iva_idx]), categorical_feature=CAT_IDX, reference=dtr_f)
    bst_f = lgb.train(p_f, dtr_f, num_boost_round=400, valid_sets=[dva_f], callbacks=[lgb.early_stopping(25, verbose=False)])
    pred_f_lgb = np.exp(bst_f.predict(X_all[te_idx], raw_score=True))

    p_fm = dict(p_f, monotone_constraints=MONO)
    bst_fm = lgb.train(p_fm, dtr_f, num_boost_round=400, valid_sets=[dva_f], callbacks=[lgb.early_stopping(25, verbose=False)])
    pred_f_mono = np.exp(bst_fm.predict(X_all[te_idx], raw_score=True))

    # (6) LightGBM 严重度端
    itr_pos = itr_idx[y_nb[itr_idx] > 0]
    iva_pos = iva_idx[y_nb[iva_idx] > 0]
    p_s = dict(best_lgb_sev, objective="gamma", subsample_freq=1, seed=SEED + k, verbosity=-1)
    dtr_s = lgb.Dataset(X_all[itr_pos], label=y_amt[itr_pos] / y_nb[itr_pos], weight=y_nb[itr_pos], categorical_feature=CAT_IDX)
    dva_s = lgb.Dataset(X_all[iva_pos], label=y_amt[iva_pos] / y_nb[iva_pos], weight=y_nb[iva_pos], categorical_feature=CAT_IDX, reference=dtr_s)
    bst_s = lgb.train(p_s, dtr_s, num_boost_round=350, valid_sets=[dva_s], callbacks=[lgb.early_stopping(25, verbose=False)])
    pred_s_lgb = bst_s.predict(X_all[te_idx])

    oof["混合A_GLM频×LGB严"][te_idx] = pred_f_glm * pred_s_lgb
    oof["混合B_LGB频×GLM严"][te_idx] = pred_f_lgb * pred_s_glm
    oof["混合B_单调约束"][te_idx] = pred_f_mono * pred_s_glm
    oof["两阶段LGB"][te_idx] = pred_f_lgb * pred_s_lgb
    print(f"    Fold {k} 完成 (XGB平衡乘子={bal_factor:.4f})")

np.savez_compressed(OUT / "be_03_oof_preds.npz", y_pp=y_pp, w_exp=w_exp, fold_ids=fold_ids, **oof)

rows = []
for m in MODELS:
    p = oof[m]
    td = tweedie_deviance(y_pp, p, w_exp, p=1.5)
    rmse = float(np.sqrt(np.average((y_pp - p) ** 2, weights=w_exp)))
    mae = float(np.average(np.abs(y_pp - p), weights=w_exp))
    gini = insurance_gini(y_pp, p, w_exp)
    l10 = lift_top_q(y_pp, p, w_exp, 0.10)
    l20 = lift_top_q(y_pp, p, w_exp, 0.20)
    cr, cs, ece = calibration_metrics(y_pp, p, w_exp)
    rows.append({
        "模型": m, "Tweedie_Dev": round(td, 4), "RMSE": round(rmse, 2), "MAE": round(mae, 2),
        "Gini": round(gini, 4), "Lift_Top10": round(l10, 4), "Lift_Top20": round(l20, 4),
        "总赔付比": round(cr, 4), "校准斜率": round(cs, 4), "十分位ECE": round(ece, 2),
    })
df_res = pd.DataFrame(rows)
df_res.to_csv(OUT / "be_03_pp_metrics.csv", index=False, encoding="utf-8-sig")
print("\n[5] 比利时 beMTPL97 9 类范式 OOF 指标汇总：")
print(df_res.to_string(index=False))

# ── 300 DPI Lorenz & 十分位校准图 ─────────────────────────────────────────────
palette = {
    "两阶段GLM": "#1F78B4", "Tweedie_GLM": "#A6CEE3", "端到端XGBoost": "#33A02C",
    "端到端XGB_平衡后校准": "#66C2A5", "端到端LightGBM": "#B2DF8A",
    "混合A_GLM频×LGB严": "#FF7F00", "混合B_LGB频×GLM严": "#E31A1C",
    "混合B_单调约束": "#FB9A99", "两阶段LGB": "#6A3D9A",
}
fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
fig.suptitle("比利时车险（beMTPL97）九类纯保费范式：Lorenz 排序曲线与十分位校准", fontsize=13, fontweight="bold")

for m in MODELS:
    p = oof[m]
    order = np.argsort(p, kind="mergesort")
    w_s = w_exp[order]
    l_s = y_pp[order] * w_s
    idx_sub = np.linspace(0, len(w_s) - 1, 500, dtype=int)
    cw = np.cumsum(w_s)[idx_sub] / np.sum(w_s)
    cl = np.cumsum(l_s)[idx_sub] / np.sum(l_s)
    g = df_res.loc[df_res["模型"] == m, "Gini"].values[0]
    lw = 2.2 if m in ("混合B_LGB频×GLM严", "混合B_单调约束", "两阶段GLM") else 1.3
    ls = "--" if "单调" in m or "后校准" in m else "-"
    axes[0].plot(cw, cl, color=palette[m], lw=lw, ls=ls, label=f"{m} (Gini={g:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, label="随机基准")
axes[0].set_xlabel("按预测纯保费升序的累积暴露期占比")
axes[0].set_ylabel("累积实际赔款占比")
axes[0].set_title("(a) 暴露期加权 Lorenz 曲线")
axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
axes[0].grid(alpha=0.25)

show_c = ["两阶段GLM", "端到端XGBoost", "端到端XGB_平衡后校准", "混合B_LGB频×GLM严", "混合B_单调约束"]
max_v = 0
for m in show_c:
    p = oof[m]
    dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    p_d, a_d = [], []
    for k in range(10):
        mk = (dec.values == k)
        wk = np.sum(w_exp[mk])
        p_d.append(np.sum(p[mk] * w_exp[mk]) / wk)
        a_d.append(np.sum(y_pp[mk] * w_exp[mk]) / wk)
    max_v = max(max_v, max(p_d), max(a_d))
    axes[1].plot(p_d, a_d, "o-", color=palette[m], lw=1.8 if "混合B" in m else 1.3, ms=4.5, label=m)
axes[1].plot([0, max_v * 1.05], [0, max_v * 1.05], "k--", lw=1.0, label="完美校准线")
axes[1].set_xlabel("预测纯保费十分位加权均值（€）")
axes[1].set_ylabel("实际纯保费十分位加权均值（€）")
axes[1].set_title("(b) 十分位校准对比（含平衡后校准与单调约束）")
axes[1].legend(fontsize=8, frameon=False, loc="upper left")
axes[1].grid(alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig_be02_lorenz_calibration.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ 已保存 300 DPI 图：{FIG_DIR / 'fig_be02_lorenz_calibration.png'}")
print("✓ 03_be_pure_premium_and_monotone.py 完成")
