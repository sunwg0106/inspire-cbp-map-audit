#!/usr/bin/env python3
"""MAP 暴露数据质量与指标一致性预核查（方案 v1.1 主要终点）。

输入: work_cbro2/vitals_cohort.pkl, data/cbro2_cpb/cohort_operations.csv,
      data/cbro2_cpb/analysis_master.csv
输出: data/cbro2_cpb/map_quality_precheck.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work_cbro2"
OUT = ROOT / "data" / "cbro2_cpb"
SEED = 20261127


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * k / n, 100 * (c - h), 100 * (c + h)


def twa(t, v):
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    if len(t) == 0:
        return np.nan
    if len(t) == 1:
        return v[0]
    return float(np.sum((v[:-1] + v[1:]) / 2 * np.diff(t)) / np.sum(np.diff(t)))


def duration_below(t, v, threshold=55):
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    if len(t) < 2:
        return 0.0
    below = (v < threshold).astype(float)
    return float(np.sum(np.diff(t) * (below[:-1] + below[1:]) / 2))


def weighted_kappa(x):
    """4x4 线性加权 kappa。"""
    n = x.sum()
    row, col = x.sum(1), x.sum(0)
    exp = np.outer(row, col) / n
    W = np.array([[1 - abs(i - j) / 3 for j in range(4)] for i in range(4)])
    return 1 - (x * W).sum() / (exp * W).sum()


def main():
    results = []

    def add(metric, value, detail=""):
        results.append({"metric": metric, "value": value, "detail": detail})

    vit = pd.read_pickle(WORK / "vitals_cohort.pkl")
    cohort = pd.read_csv(OUT / "cohort_operations.csv",
                         usecols=["op_id", "cpbon_time", "cpboff_time"])
    mbp = vit[vit.item_name == "art_mbp"].merge(cohort, on="op_id", how="inner")
    w = mbp[(mbp.chart_time >= mbp.cpbon_time) &
            (mbp.chart_time <= mbp.cpboff_time)].copy()

    # 终点 1：可及性
    n_cases = mbp.op_id.nunique()
    add("cpb_cases_with_art_mbp", n_cases, "CPB 窗内有任何 art_mbp 记录的手术")
    add("cpb_mbp_readings", len(w), "CPB 窗内 art_mbp 读数总数")
    g = w.groupby("op_id").agg(
        n=("value", "size"),
        n_inv=("value", lambda s: int(((s < 20) | (s > 200)).sum())),
        n_52=("value", lambda s: int((s == 52).sum())),
    )
    add("readings_median_per_case", float(g.n.median()),
        f"IQR {g.n.quantile(.25):.0f}-{g.n.quantile(.75):.0f}")
    add("cases_ge2_valid", int((g.n - g.n_inv >= 2).sum()),
        f"可计算 TWA 与 below55，共 {n_cases} 例")

    # 终点 2：伪值率
    for lab, mask in [("<20", w.value < 20), ("=6", w.value == 6),
                      (">200", w.value > 200), ("=52", w.value == 52)]:
        k = int(mask.sum())
        pct, lo, hi = wilson(k, len(w))
        add(f"readings_{lab}_pct", round(pct, 3), f"95%CI {lo:.2f}-{hi:.2f}")
    for lab, col in [("<20_or_>200", "n_inv"), ("=52", "n_52")]:
        k = int((g[col] > 0).sum())
        pct, lo, hi = wilson(k, len(g))
        add(f"cases_with_{lab}_pct", round(pct, 3), f"95%CI {lo:.2f}-{hi:.2f}")

    # 过滤规则影响：额外排除 =52
    valid = w[w.value.between(20, 200)]
    rows = []
    for op, grp in valid.groupby("op_id"):
        grp = grp.sort_values("chart_time")
        grp2 = grp[grp.value != 52]
        rows.append({
            "op_id": op,
            "dtwa": twa(grp2.chart_time, grp2.value) - twa(grp.chart_time, grp.value),
            "dbelow55": duration_below(grp2.chart_time, grp2.value)
                        - duration_below(grp.chart_time, grp.value),
        })
    imp = pd.DataFrame(rows)
    add("exclude52_delta_twa_median", round(imp.dtwa.median(), 3), "mmHg")
    add("exclude52_delta_twa_gt3_pct", round(100 * (imp.dtwa.abs() > 3).mean(), 2), "% 病例")
    add("exclude52_delta_below55_median", round(imp.dbelow55.median(), 2), "分钟")
    add("exclude52_delta_below55_gt30_pct",
        round(100 * (imp.dbelow55.abs() > 30).mean(), 2), "% 病例")

    # 终点 3：一致性
    ma = pd.read_csv(OUT / "analysis_master.csv")
    d = ma[ma.art_mbp_twa_cpb.notna() & ma.map_below55_duration.notna()].copy()
    rng = np.random.default_rng(SEED)
    rho = stats.spearmanr(d.art_mbp_twa_cpb, d.map_below55_duration)
    boots_rho = [stats.spearmanr(
        d.art_mbp_twa_cpb.iloc[idx], d.map_below55_duration.iloc[idx]).statistic
        for idx in (rng.integers(0, len(d), len(d)) for _ in range(500))]
    add("spearman_twa_below55", round(rho.statistic, 4),
        f"P={rho.pvalue:.3g}, bootstrap 95%CI "
        f"{np.percentile(boots_rho, 2.5):.3f}-{np.percentile(boots_rho, 97.5):.3f}")
    rho2 = stats.spearmanr(d.map_min_cpb, d.map_below55_duration)
    boots_rho2 = [stats.spearmanr(
        d.map_min_cpb.iloc[idx], d.map_below55_duration.iloc[idx]).statistic
        for idx in (rng.integers(0, len(d), len(d)) for _ in range(500))]
    add("spearman_min_below55", round(rho2.statistic, 4),
        f"P={rho2.pvalue:.3g}, bootstrap 95%CI "
        f"{np.percentile(boots_rho2, 2.5):.3f}-{np.percentile(boots_rho2, 97.5):.3f}")
    d["twa_q"] = pd.qcut(d.art_mbp_twa_cpb, 4, labels=False)
    d["b55_q"] = pd.qcut(d.map_below55_duration, 4, labels=False)
    ct = pd.crosstab(d.b55_q, d.twa_q).reindex(
        index=range(4), columns=range(4), fill_value=0).values
    x = ct.astype(float)
    add("quartile_exact_agreement_pct", round(100 * np.trace(x) / x.sum(), 2), "%")
    add("weighted_kappa", round(weighted_kappa(x), 4), "线性加权")
    boots = []
    for _ in range(500):
        sample = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        ct_b = pd.crosstab(sample.b55_q, sample.twa_q).reindex(
            index=range(4), columns=range(4), fill_value=0).values.astype(float)
        boots.append(weighted_kappa(ct_b))
    add("weighted_kappa_ci95",
        f"{np.percentile(boots, 2.5):.3f}-{np.percentile(boots, 97.5):.3f}",
        "bootstrap 500 次")
    add("extreme_discordant_pct",
        round(100 * (x[3, 0] + x[0, 3]) / x.sum(), 2), "%")

    # 次要：验证性 AKI 关联（同一队列、同一协变量）
    cov = ["age", "cpb_duration", "bt_min_cpb", "rbc_total", "nepi_total"]
    dv = d[d.aki.notna()].dropna(subset=cov).copy()
    add("validation_n", len(dv), "AKI 可判定且暴露/协变量完整")
    add("validation_aki_events", int(dv.aki.sum()), f"{dv.aki.mean():.1%}")
    for name, col, scale, label in [
        ("below55", "map_below55_duration", 10, "每 10 min"),
        ("twa", "art_mbp_twa_cpb", 10, "每 10 mmHg"),
    ]:
        X = sm.add_constant(dv[cov].assign(**{col: dv[col] / scale}))
        fit = sm.Logit(dv.aki.astype(int), X).fit(disp=0)
        lo, hi = np.exp(fit.conf_int().loc[col])
        add(f"validation_or_{name}", round(float(np.exp(fit.params[col])), 4),
            f"{label}, 95%CI {lo:.3f}-{hi:.3f}, P={fit.pvalues[col]:.4f}")

    out = pd.DataFrame(results)
    out.to_csv(OUT / "map_quality_precheck.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nSaved: {OUT / 'map_quality_precheck.csv'}")


if __name__ == "__main__":
    main()
