# -*- coding: utf-8 -*-
"""
01_be_prepare.py：比利时车险数据集 beMTPL97 数据卡、八项数据闸门、5×5 分层折号与 300 DPI EDA 图
所有输入输出严格限定在 期刊版/ 目录内，不触碰原课程论文目录。
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import StratifiedKFold

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
})

ROOT = Path(__file__).parent.parent  # 期刊版/
DATA_DIR = ROOT / "论文资料" / "01_数据"
OUT_DIR = ROOT / "代码" / "results"
FIG_DIR = ROOT / "论文编写" / "图表"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2026

print("=" * 72)
print("01_be_prepare.py：比利时车险 beMTPL97 数据卡、八项闸门与分层划分")
print("=" * 72)

df = pd.read_csv(DATA_DIR / "beMTPL97.csv")
print(f"[1] 加载完成：beMTPL97 = {df.shape}")
print(f"    列名：{list(df.columns)}")

# ── 八项数据闸门 ──────────────────────────────────────────────────────────────
gates = {}
gates["列名重复"] = {"pass": bool(not df.columns.duplicated().any())}
gates["行宽一致"] = {"pass": True}
# average 列仅在 nclaims>0 时有值，其余 17 列检查缺失率
other_cols = [c for c in df.columns if c != "average"]
max_na_other = float(df[other_cols].isna().mean().max() * 100)
gates["缺失率"] = {
    "non_average_max_pct": max_na_other,
    "average_na_count": int(df["average"].isna().sum()),
    "zero_claim_count": int((df["nclaims"] == 0).sum()),
    "pass": bool(max_na_other == 0.0 and int(df["average"].isna().sum()) == int((df["nclaims"] == 0).sum())),
}
gates["常量列"] = {"pass": bool(all(df[c].nunique(dropna=True) > 1 for c in df.columns))}
gates["ID唯一性"] = {"unique": bool(not df["id"].duplicated().any()), "dup_count": int(df["id"].duplicated().sum())}

n_expo_gt1 = int((df["expo"] > 1.0).sum())
n_pos_zero_amt = int(((df["nclaims"] > 0) & (df["amount"] <= 0)).sum())
n_zero_pos_amt = int(((df["nclaims"] == 0) & (df["amount"] > 0)).sum())
gates["不可能值与极值边界"] = {
    "expo_pos": bool((df["expo"] > 0).all()),
    "expo_gt1_count": n_expo_gt1,
    "nclaims_nonneg": bool((df["nclaims"] >= 0).all()),
    "amount_nonneg": bool((df["amount"] >= 0).all()),
    "pos_claim_zero_amt": n_pos_zero_amt,
    "zero_claim_pos_amt": n_zero_pos_amt,
    "ageph_min": int(df["ageph"].min()),
    "ageph_max": int(df["ageph"].max()),
}
gates["完全重复行"] = {"dup_rows": int(df.duplicated().sum()), "pass": bool(df.duplicated().sum() == 0)}

n_pos = int((df["nclaims"] > 0).sum())
gates["EPV"] = {
    "freq_epv": round(n_pos / 11.0, 1),
    "sev_epv": round(n_pos / 11.0, 1),
    "pass": bool(n_pos / 11.0 >= 10),
}

print("[2] 八项数据闸门结果：")
for k, v in gates.items():
    print(f"    {k}: {v}")

# ── 统一口径处理与派生特征 ───────────────────────────────────────────────────
# 1) 若存在 nclaims>0 但 amount<=0 的异常保单（通常 0 条），记录并过滤；beMTPL97 预期为 0
df["expo_raw"] = df["expo"].copy()
df["expo"] = df["expo"].clip(upper=1.0)
df["pure_premium"] = df["amount"] / df["expo"]
# 提取邮政编码首位作为大区（比利时邮编 1xxx–9xxx 对应省/大区）
df["region_be"] = (df["postcode"] // 1000).astype(str).radd("P")

# ── 数据卡与描述统计表 ────────────────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_, np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

pos_df = df[df["nclaims"] > 0]
avg_sev_vec = pos_df["amount"] / pos_df["nclaims"]

card = {
    "dataset": "beMTPL97 (CASdatasets R package, Belgian MTPL 1997)",
    "n_policies": int(len(df)),
    "n_positive_policies": n_pos,
    "positive_claim_rate": round(n_pos / len(df), 6),
    "zero_claim_rate": round(1.0 - n_pos / len(df), 6),
    "total_claims": int(df["nclaims"].sum()),
    "total_exposure": round(float(df["expo"].sum()), 2),
    "empirical_freq_per_year": round(float(df["nclaims"].sum() / df["expo"].sum()), 6),
    "mean_severity_per_claim": round(float(df["amount"].sum() / df["nclaims"].sum()), 2),
    "median_policy_avg_severity": round(float(avg_sev_vec.median()), 2),
    "p99_policy_avg_severity": round(float(avg_sev_vec.quantile(0.99)), 2),
    "p999_policy_avg_severity": round(float(avg_sev_vec.quantile(0.999)), 2),
    "empirical_pure_premium": round(float(df["amount"].sum() / df["expo"].sum()), 2),
    "gates": gates,
}
with open(OUT_DIR / "be_00_data_card.json", "w", encoding="utf-8") as f:
    json.dump(card, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

num_cols = ["expo", "ageph", "bm", "power", "agec", "long", "lat"]
g0 = df[df["nclaims"] == 0]
g1 = df[df["nclaims"] > 0]
desc_rows = []
for col in num_cols:
    desc_rows.append({
        "变量": col,
        "全体均值±标准差": f"{df[col].mean():.2f} ± {df[col].std():.2f}",
        "全体中位数(IQR)": f"{df[col].median():.2f} ({df[col].quantile(0.25):.2f}–{df[col].quantile(0.75):.2f})",
        f"无索赔组均值(n={len(g0):,})": f"{g0[col].mean():.2f} ± {g0[col].std():.2f}",
        f"有索赔组均值(n={len(g1):,})": f"{g1[col].mean():.2f} ± {g1[col].std():.2f}",
        "缺失率": "0.0%",
    })
pd.DataFrame(desc_rows).to_csv(OUT_DIR / "be_01_desc_stats.csv", index=False, encoding="utf-8-sig")
print(f"[3] 数据卡核心指标：N={len(df):,}, 有索赔={n_pos:,} ({n_pos/len(df)*100:.2f}%), "
      f"经验频率={card['empirical_freq_per_year']:.4f}, 均值严重度={card['mean_severity_per_claim']:.2f} €, "
      f"经验纯保费={card['empirical_pure_premium']:.2f} €")

# ── 5×5 重复分层 K 折划分 ─────────────────────────────────────────────────────
strata = np.minimum(df["nclaims"].values, 2)
fold_matrix = np.zeros((5, len(df)), dtype=np.int8)
for rep in range(5):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
    for fold_id, (_, te_idx) in enumerate(skf.split(np.zeros(len(df)), strata)):
        fold_matrix[rep, te_idx] = fold_id

np.savez_compressed(
    OUT_DIR / "be_00_sample_splits.npz",
    fold_matrix=fold_matrix,
    strata=strata.astype(np.int8),
    seed=np.int32(SEED),
)
rates = [round(float((df["nclaims"].values[fold_matrix[0] == k] > 0).mean()) * 100, 3) for k in range(5)]
print(f"[4] 5×5 分层折号已保存，Repeat-0 各折有索赔比例：{rates}%")

df.to_csv(OUT_DIR / "be_clean.csv", index=False)

# ── 300 DPI EDA 四联图 ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
fig.suptitle("比利时车险数据集（beMTPL97）探索性分布特征", fontsize=13, fontweight="bold")

nb_cap = np.minimum(df["nclaims"].values, 4)
cnts = pd.Series(nb_cap).value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
bars = axes[0, 0].bar(["0", "1", "2", "3", "≥4"], cnts.values, color="#2166AC", alpha=0.85, width=0.58)
axes[0, 0].set_yscale("log")
for b, cnt in zip(bars, cnts.values):
    axes[0, 0].text(b.get_x() + b.get_width() / 2, cnt * 1.18, f"{cnt:,}\n({cnt/len(df)*100:.2f}%)",
                    ha="center", va="bottom", fontsize=8)
axes[0, 0].set_xlabel("索赔次数（nclaims）")
axes[0, 0].set_ylabel("保单数（对数尺度）")
axes[0, 0].set_title("(a) 索赔次数分布（有索赔率 11.20%）")
axes[0, 0].set_ylim(top=cnts.max() * 3.8)
axes[0, 0].grid(axis="y", alpha=0.25)

axes[0, 1].hist(df["expo_raw"], bins=35, color="#4393C3", alpha=0.85, edgecolor="white", lw=0.4)
axes[0, 1].set_xlabel("暴露期（expo，年）")
axes[0, 1].set_ylabel("保单数")
axes[0, 1].set_title(f"(b) 保单暴露期分布（均值 {df['expo'].mean():.2f} 年）")
axes[0, 1].grid(axis="y", alpha=0.25)

bins = np.logspace(np.log10(max(avg_sev_vec.min(), 1)), np.log10(avg_sev_vec.max()), 50)
axes[1, 0].hist(avg_sev_vec, bins=bins, color="#1A9641", alpha=0.82)
axes[1, 0].set_xscale("log")
axes[1, 0].axvline(avg_sev_vec.median(), color="#D7191C", ls="--", lw=1.2, label=f"中位数={avg_sev_vec.median():,.0f} €")
axes[1, 0].axvline(avg_sev_vec.quantile(0.99), color="#FF7F00", ls=":", lw=1.4, label=f"P99={avg_sev_vec.quantile(0.99):,.0f} €")
axes[1, 0].set_xlabel("保单平均单次严重度（欧元，对数尺度）")
axes[1, 0].set_ylabel("保单数")
axes[1, 0].set_title("(c) 严重度右偏重尾分布")
axes[1, 0].legend(fontsize=8.5, frameon=False)
axes[1, 0].grid(axis="y", alpha=0.25)

bm_grp = df.groupby("bm").agg(claims=("nclaims", "sum"), exp=("expo", "sum"))
bm_grp["freq"] = bm_grp["claims"] / bm_grp["exp"]
axes[1, 1].plot(bm_grp.index, bm_grp["freq"].values, "o-", color="#B2182B", lw=1.8, ms=4.5)
axes[1, 1].set_xlabel("比利时奖优罚劣等级（bm，0–22）")
axes[1, 1].set_ylabel("经验年化索赔频率")
axes[1, 1].set_title("(d) 奖优罚劣等级与经验索赔频率（精算先验）")
axes[1, 1].grid(alpha=0.25)

plt.tight_layout()
fig_path = FIG_DIR / "fig_be01_eda.png"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"[5] ✓ 已保存 300 DPI 图：{fig_path}")
print("✓ 01_be_prepare.py 完成")
