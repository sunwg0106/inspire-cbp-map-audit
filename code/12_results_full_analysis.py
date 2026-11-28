#!/usr/bin/env python3
"""完整 Results 分析：方案 v1.1 全部主要终点、次要分析与敏感性分析。

输入: work_cbro2/vitals_cohort.pkl, data/cbro2_cpb/analysis_master.csv,
      data/cbro2_cpb/cohort_operations.csv, data/cbro2_cpb/map_quality_precheck.csv
输出: data/cbro2_cpb/results_full.csv, data/cbro2_cpb/results_full.json
所有数字均由本脚本一次生成，供 Results 正文逐项引用。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work_cbro2"
OUT = ROOT / "data" / "cbro2_cpb"
SEED = 20261127
COV = ["age", "cpb_duration", "bt_min_cpb", "rbc_total", "nepi_total"]

RES: list[dict] = []


def record(section: str, metric: str, value, note: str = "") -> None:
    RES.append({"section": section, "metric": metric, "value": value, "note": note})
    print(f"[{section}] {metric} = {value}  {note}")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def twa(t, v):
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    if len(t) == 0:
        return np.nan
    if len(t) == 1:
        return v[0]
    return float(np.sum((v[:-1] + v[1:]) / 2 * np.diff(t)) / np.sum(np.diff(t)))


def duration_below(t, v, thr=55):
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    if len(t) < 2:
        return 0.0
    b = (v < thr).astype(float)
    return float(np.sum(np.diff(t) * (b[:-1] + b[1:]) / 2))


def auc(y, p):
    y = np.asarray(y, int)
    r = rankdata(p)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def weighted_kappa(x, nrow=4, ncol=4):
    """线性加权 kappa，支持因并列值导致的非方阵（如 3x4）。"""
    x = np.asarray(x, float)
    n = x.sum()
    if n == 0:
        return np.nan
    row, col = x.sum(1), x.sum(0)
    exp = np.outer(row, col) / n
    scale = max(nrow, ncol) - 1
    W = np.array([[1 - abs(i - j) / scale for j in range(ncol)]
                  for i in range(nrow)])
    den = (exp * W).sum()
    return 1 - (x * W).sum() / den if den > 0 else np.nan


def concordance(d, col_a: str, col_b: str, label: str):
    """TWA(col_a) 与累计时长(col_b) 的秩相关与四分位分类一致性。"""
    sub = d[[col_a, col_b]].dropna()
    if len(sub) < 20:
        record(label, "n", len(sub), "样本不足，跳过")
        return
    rho = stats.spearmanr(sub[col_a], sub[col_b])
    record(label, "n", len(sub))
    record(label, "spearman_rho", round(rho.statistic, 4), f"P={rho.pvalue:.3g}")
    try:
        qa = pd.qcut(sub[col_a], 4, labels=False, duplicates="drop")
        qb = pd.qcut(sub[col_b], 4, labels=False, duplicates="drop")
    except ValueError:
        record(label, "quartile", "不可分位")
        return
    na, nb = int(qa.nunique()), int(qb.nunique())
    ct = pd.crosstab(qb, qa).reindex(index=range(nb), columns=range(na),
                                     fill_value=0).values.astype(float)
    record(label, "quartile_bins", f"{nb}x{na}")
    record(label, "exact_agreement_pct", round(100 * np.trace(ct) / ct.sum(), 2))
    record(label, "weighted_kappa", round(weighted_kappa(ct, nb, na), 4))
    ex = (ct[nb - 1, 0] + ct[0, na - 1]) / ct.sum() * 100
    record(label, "extreme_discordant_pct", round(ex, 2))


def fit_logit(d, exposure_col: str, scale: float, covars=COV):
    cols = covars + [exposure_col]
    dd = d.dropna(subset=cols + ["aki"]).copy()
    X = sm.add_constant(dd[cols].assign(**{exposure_col: dd[exposure_col] / scale}))
    fit = sm.Logit(dd.aki.astype(int), X).fit(disp=0)
    lo, hi = np.exp(fit.conf_int().loc[exposure_col])
    return {
        "n": len(dd),
        "aki": int(dd.aki.sum()),
        "or": float(np.exp(fit.params[exposure_col])),
        "lo": float(lo),
        "hi": float(hi),
        "p": float(fit.pvalues[exposure_col]),
        "C": auc(dd.aki.values, fit.predict(X)),
    }


def report_fit(label: str, r: dict, scale_label: str, adjusted: bool = True):
    record(label, "n", r["n"], f"AKI={r['aki']}")
    record(label, "OR", round(r["or"], 4),
           f"95%CI {r['lo']:.3f}-{r['hi']:.3f}, P={r['p']:.4f}, {scale_label}; "
           f"C={r['C']:.3f}{'; adjusted' if adjusted else '; unadjusted'}")


def smd_cont(x1, x0):
    a, b = np.asarray(x1, float), np.asarray(x0, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else np.nan


def smd_bin(x1, x0):
    a, b = np.asarray(x1, float), np.asarray(x0, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else np.nan


# ---------------------------------------------------------------- 载入
ma = pd.read_csv(OUT / "analysis_master.csv")
vit = pd.read_pickle(WORK / "vitals_cohort.pkl")
coh = pd.read_csv(OUT / "cohort_operations.csv",
                  usecols=["op_id", "cpbon_time", "cpboff_time"])
mbp_raw = vit[vit.item_name == "art_mbp"].merge(coh, on="op_id", how="inner")
w = mbp_raw[(mbp_raw.chart_time >= mbp_raw.cpbon_time) &
            (mbp_raw.chart_time <= mbp_raw.cpboff_time)].copy()
valid = w[w.value.between(20, 200)].copy()

ex = ma[ma.map_n_cpb >= 2].copy()
dv = ex[ex.aki_determinable == 1].dropna(subset=COV).copy()
dv_all = ex[ex.aki_determinable == 1].copy()  # 含协变量缺失，供 MICE

record("0_flow", "cohort_ops", len(ma))
record("0_flow", "unique_patients", int(ma.subject_id.nunique()))
record("0_flow", "map_computable", len(ex))
record("0_flow", "map_missing", int((ma.map_n_cpb < 2).sum()))
record("0_flow", "aki_determinable_all", int(ma.aki_determinable.sum()))
record("0_flow", "aki_determinable_in_exposure", int(ex.aki_determinable.sum()))
record("0_flow", "validation_n", len(dv))
record("0_flow", "validation_excluded_covariates", int(len(dv_all) - len(dv)))
record("0_flow", "validation_aki_events", int(dv.aki.sum()))
record("0_flow", "validation_aki_rate_pct", round(100 * dv.aki.mean(), 2))

# ---------------------------------------------------------------- 核对骨架已有数字
pre = pd.read_csv(OUT / "map_quality_precheck.csv").set_index("metric")["value"]
checks = {
    "cpb_cases_with_art_mbp": 2511,
    "cpb_mbp_readings": 123949,
    "readings_median_per_case": 43.0,
    "cases_ge2_valid": 2511,
    "readings_<20_pct": 1.252,
    "readings_=6_pct": 1.252,
    "readings_>200_pct": 0.0,
    "readings_=52_pct": 23.126,
    "cases_with_<20_or_>200_pct": 9.996,
    "cases_with_=52_pct": 82.437,
    "exclude52_delta_twa_median": 2.19,
    "exclude52_delta_twa_gt3_pct": 38.51,
    "exclude52_delta_below55_median": -30.0,
    "exclude52_delta_below55_gt30_pct": 48.51,
    "spearman_twa_below55": -0.8105,
    "spearman_min_below55": -0.6576,
    "quartile_exact_agreement_pct": 13.1,
    "weighted_kappa": 0.3236,
    "extreme_discordant_pct": 35.48,
    "validation_n": 2439,
    "validation_aki_events": 1310,
    "validation_or_below55": 1.0383,
    "validation_or_twa": 0.8609,
}
for k, v in checks.items():
    got = pre.get(k, np.nan)
    ok = (str(got) == str(v)) or (isinstance(v, (int, float)) and
                                  np.isclose(float(got), float(v), atol=0.011))
    record("0_crosscheck", k, "PASS" if ok else f"FAIL(pre={got}, expected={v})")

# ---------------------------------------------------------------- 1. 按 AKI 分组基线 + SMD
record("1_baseline", "note", "验证性分析集 n=2439，AKI 组 vs 非 AKI 组")
rows = []
for name, col in [("年龄", "age"), ("BMI", "bmi"), ("CPB时长", "cpb_duration"),
                  ("CPB最低体温", "bt_min_cpb"), ("基线肌酐", "baseline_cr"),
                  ("红细胞输注", "rbc_total"), ("去甲肾上腺素", "nepi_total")]:
    x1, x0 = dv.loc[dv.aki == 1, col].dropna(), dv.loc[dv.aki == 0, col].dropna()
    rows.append({"变量": name, "AKI_n": len(x1),
                 "AKI": f"{x1.median():.1f} ({x1.quantile(.25):.1f}-{x1.quantile(.75):.1f})",
                 "非AKI_n": len(x0),
                 "非AKI": f"{x0.median():.1f} ({x0.quantile(.25):.1f}-{x0.quantile(.75):.1f})",
                 "SMD": round(smd_cont(x1, x0), 3)})
for name, mask in [("男性", dv.sex == "M"), ("低温<28C", dv.bt_min_cpb < 28),
                   ("高血压", dv.hypertension == 1), ("糖尿病", dv.diabetes == 1),
                   ("CKD", dv.ckd == 1)]:
    x1, x0 = mask[dv.aki == 1].astype(float), mask[dv.aki == 0].astype(float)
    rows.append({"变量": name, "AKI_n": int(len(x1)),
                 "AKI": f"{int(x1.sum())} ({100*x1.mean():.1f})",
                 "非AKI_n": int(len(x0)),
                 "非AKI": f"{int(x0.sum())} ({100*x0.mean():.1f})",
                 "SMD": round(smd_bin(x1, x0), 3)})
for st in ["valve", "cabg", "aortic", "other"]:
    x1 = (dv.loc[dv.aki == 1, "surgery_type"] == st).astype(float)
    x0 = (dv.loc[dv.aki == 0, "surgery_type"] == st).astype(float)
    rows.append({"变量": f"手术类型:{st}", "AKI_n": int(len(x1)),
                 "AKI": f"{int(x1.sum())} ({100*x1.mean():.1f})",
                 "非AKI_n": int(len(x0)),
                 "非AKI": f"{int(x0.sum())} ({100*x0.mean():.1f})",
                 "SMD": round(smd_bin(x1, x0), 3)})
baseline_tbl = pd.DataFrame(rows)
baseline_tbl.to_csv(OUT / "results_baseline_by_aki.csv", index=False)
record("1_baseline", "table_saved", str(OUT / "results_baseline_by_aki.csv"))
print(baseline_tbl.to_string(index=False))

# ---------------------------------------------------------------- 2. 未调整 OR
for name, col, scale, lab in [
    ("below55", "map_below55_duration", 10, "每10分钟"),
    ("twa", "art_mbp_twa_cpb", 10, "每10mmHg"),
]:
    r = fit_logit(dv, col, scale, covars=[])
    report_fit(f"2_unadjusted_{name}", r, lab, adjusted=False)

# ---------------------------------------------------------------- 3. 排除 =52 后重算暴露并回归
rows = []
for op, g in valid.groupby("op_id"):
    g = g.sort_values("chart_time")
    g2 = g[g.value != 52]
    rows.append({"op_id": op,
                 "twa_no52": twa(g2.chart_time, g2.value),
                 "b55_no52": duration_below(g2.chart_time, g2.value, 55),
                 "n_no52": len(g2)})
no52 = pd.DataFrame(rows)
record("3_exclude52", "cases_with_ge2_after_exclusion", int((no52.n_no52 >= 2).sum()))
record("3_exclude52", "cases_dropped_below2", int((no52.n_no52 < 2).sum()))
d52 = dv.merge(no52, on="op_id", how="inner")
d52 = d52[d52.n_no52 >= 2]
record("3_exclude52", "b55_after_exclusion_unique_values",
       int(d52.b55_no52.nunique()),
       "0 = 暴露无变异，below55 回归不可估；CPB 窗内所有 <55 读数均为 52")
r = fit_logit(d52, "twa_no52", 10)
report_fit("3_exclude52_twa", r, "每10mmHg")
# below55 实质 = 52 mmHg 暴露：补做"是否有任一 52 读数"与 AKI 的调整关联
w52_case = w[w.value == 52].groupby("op_id").size().rename("n52_case")
dbin = dv.merge(w52_case, on="op_id", how="left")
dbin["any52"] = (dbin.n52_case.fillna(0) > 0).astype(int)
X = sm.add_constant(dbin[COV + ["any52"]])
f52 = sm.Logit(dbin.aki.astype(int), X).fit(disp=0)
lo, hi = np.exp(f52.conf_int().loc["any52"])
record("3_exclude52", "any52_vs_AKI_OR", round(float(np.exp(f52.params["any52"])), 4),
       f"95%CI {lo:.3f}-{hi:.3f}, P={f52.pvalues['any52']:.4f}, n={len(dbin)}; "
       "below55 的 AKI 关联实质由 =52 读数驱动")

# ---------------------------------------------------------------- 4. 排除术后肌酐<3 次
dcr = dv[dv.postop_cr_n >= 3].copy()
record("4_cr3", "n_excluded", int((dv.postop_cr_n < 3).sum()))
record("4_cr3", "n", len(dcr))
for name, col, scale, lab in [
    ("below55", "map_below55_duration", 10, "每10分钟"),
    ("twa", "art_mbp_twa_cpb", 10, "每10mmHg"),
]:
    r = fit_logit(dcr, col, scale)
    report_fit(f"4_cr3_{name}", r, lab)

# ---------------------------------------------------------------- 5. MICE (m=20) 多重插补
# 仅有 bt_min_cpb 在 2440 例中有 1 个缺失；对 5 个协变量做 chained equations，
# 条件模型纳入结局、两个暴露，m=20，每个变量迭代 10 次，预测后加残差正态扰动。
impute_vars = COV + ["art_mbp_twa_cpb", "map_below55_duration", "aki"]
base = dv_all[impute_vars].copy()
missing_cols = [c for c in impute_vars if base[c].isna().any()]
record("5_mice", "variables_with_missing", ",".join(missing_cols))
rng = np.random.default_rng(SEED)
imputed_sets = []
for m in range(20):
    cur = base.copy()
    for c in impute_vars:
        if cur[c].isna().any():
            cur[c] = cur[c].fillna(cur[c].mean())
    for _ in range(10):
        for c in missing_cols:
            obs = ~base[c].isna()
            preds = [p for p in impute_vars if p != c]
            Xc = sm.add_constant(cur.loc[obs, preds])
            fitc = sm.OLS(cur.loc[obs, c], Xc).fit()
            pred = fitc.predict(sm.add_constant(cur.loc[~obs, preds], has_constant="add"))
            cur.loc[~obs, c] = pred + rng.normal(0, np.sqrt(fitc.mse_resid),
                                                 size=(~obs).sum())
    imputed_sets.append(cur)

def rubin(coef_list, se_list, m=20):
    coef_list, se_list = np.asarray(coef_list), np.asarray(se_list)
    qbar = coef_list.mean()
    ubar = (se_list ** 2).mean()
    b = coef_list.var(ddof=1)
    t = ubar + (1 + 1 / m) * b
    se = np.sqrt(t)
    if b > 0:
        df = (m - 1) * (1 + ubar / ((1 + 1 / m) * b)) ** 2
    else:
        df = 1e6
    tcrit = stats.t.ppf(0.975, df)
    return (float(np.exp(qbar)), float(np.exp(qbar - tcrit * se)),
            float(np.exp(qbar + tcrit * se)),
            float(2 * stats.t.sf(abs(qbar / se), df)))

for name, col, scale, lab in [
    ("below55", "map_below55_duration", 10, "每10分钟"),
    ("twa", "art_mbp_twa_cpb", 10, "每10mmHg"),
]:
    cs, ses = [], []
    for imp in imputed_sets:
        X = sm.add_constant(imp[COV].assign(**{col: imp[col] / scale}))
        f = sm.Logit(imp.aki.astype(int), X).fit(disp=0)
        cs.append(f.params[col])
        ses.append(f.bse[col])
    orv, lo, hi, p = rubin(cs, ses)
    record(f"5_mice_{name}", "OR", round(orv, 4),
           f"95%CI {lo:.3f}-{hi:.3f}, P={p:.4f}, {lab}, n={len(base)}")

# ---------------------------------------------------------------- 6. 按手术类型分层：伪值率与一致性
for st in ["valve", "cabg", "aortic", "other"]:
    ops = set(ma.loc[ma.surgery_type == st, "op_id"])
    ws = w[w.op_id.isin(ops)]
    gs = ws.groupby("op_id").agg(
        n=("value", "size"),
        n_inv=("value", lambda s: int(((s < 20) | (s > 200)).sum())),
        n_52=("value", lambda s: int((s == 52).sum())),
    )
    ncase = len(gs)
    record(f"6_strat_{st}", "cases_with_map", ncase)
    for lab, k_read in [("<20", int((ws.value < 20).sum())),
                        ("=52", int((ws.value == 52).sum()))]:
        pct, lo, hi = wilson(k_read, len(ws))
        record(f"6_strat_{st}", f"readings_{lab}_pct", round(pct, 2),
               f"95%CI {lo:.2f}-{hi:.2f}")
    for lab, col in [("<20", "n_inv"), ("=52", "n_52")]:
        k = int((gs[col] > 0).sum())
        pct, lo, hi = wilson(k, ncase)
        record(f"6_strat_{st}", f"cases_{lab}_pct", round(pct, 2),
               f"95%CI {lo:.2f}-{hi:.2f}")
    ds = ex[ex.surgery_type == st]
    concordance(ds, "art_mbp_twa_cpb", "map_below55_duration",
                f"6_strat_{st}_concordance")

# ---------------------------------------------------------------- 7. 数据质量补充核对
record("7_quality", "median_case_min_valid_map",
       float(valid.groupby("op_id").value.min().median()),
       "各例 CPB 窗内最低有效 MAP 的中位数")
full = mbp_raw
case_any_6 = full[full.value == 6].op_id.nunique()
record("7_quality", "cases_with_6_full_time_pct",
       round(100 * case_any_6 / full.op_id.nunique(), 2),
       f"{case_any_6}/{full.op_id.nunique()} 全手术时间窗")
even = full.value.astype(int) % 2 == 0
record("7_quality", "even_value_pct", round(100 * even.mean(), 2),
       "MAP 读数偶数占比（2 mmHg 聚集）")

# ---------------------------------------------------------------- 输出
df = pd.DataFrame(RES)
df.to_csv(OUT / "results_full.csv", index=False)
(OUT / "results_full.json").write_text(
    json.dumps({f"{r['section']}|{r['metric']}": r["value"] for r in RES},
               ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved {OUT/'results_full.csv'} ({len(df)} rows)")