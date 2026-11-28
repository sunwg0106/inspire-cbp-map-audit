#!/usr/bin/env python3
"""
INSPIRE v1.4.2 — 研究设计落地：CPB期间 cbro2 轨迹与 CSA-AKI
按研究方案 PDF v1.0 (2026-11-27) 第 8 节变量提取表生成衍生 CSV，
并执行第 9 节数据可行性核查清单。

输入：INSPIRE v1.4.2 原始 CSV（department/operations/vitals/labs/ward_vitals/diagnosis）
输出：data/cbro2_cpb/ 下 6 张衍生表 + 合并症矩阵 + 可行性报告 + 主分析底表

注意：
  - Relative Time 单位为分钟（CPB 时长中位数 195，落在方案 60–300 → 分钟区间）。
  - cbro2 有效值定义为 0 <= value <= 100（%）；>100 视为设备伪值，不计入特征。
  - 时间窗积分采用相邻采样点的梯形法（两侧均低于阈值记全长，一侧低于记半长）。
  - 基线 cbro2：cpbon 前 10 分钟内均值；若不足 3 点，改用 cpbon 后前 5 分钟均值。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/Users/irohwg/Downloads/inspire-a-publicly-available-research-dataset-for-perioperative-medicine-1.4.2")
ROOT = Path("/Users/irohwg/Downloads/Python-INSPIRE_reproducibility")
WORK = ROOT / "work_cbro2"
OUT = ROOT / "data" / "cbro2_cpb"
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

CHUNK = 500_000
MIN = 1  # minutes

VITAL_ITEMS = {"cbro2", "bt", "rbc", "ffp", "nepi", "epii", "art_mbp"}
WARD_ITEMS = {"uo", "crrt", "vent", "ecmo", "iabp"}

COMORBIDITY_PREFIX = {
    "hypertension": ("I10", "I11", "I12", "I13", "I14", "I15"),
    "diabetes": ("E10", "E11", "E12", "E13", "E14"),
    "cad": ("I20", "I21", "I22", "I23", "I24", "I25"),
    "heart_failure": ("I50",),
    "afib": ("I48",),
    "valvular_disease": ("I34", "I35", "I36", "I37"),
    "cerebrovascular": ("I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"),
    "aortic_aneurysm": ("I71",),
    "peripheral_vascular": ("I70", "I73"),
    "ckd": ("N18",),
    "copd": ("J44",),
    "pneumonia": ("J18",),
    "malignancy": tuple(f"C{i:02d}" for i in range(0, 100)),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_filtered_big(path, usecols, item_col, keep_items, id_col, keep_ids, dtype):
    """分块读取大 CSV，仅保留目标 item 与队列内 ID。"""
    parts = []
    total = 0
    kept = 0
    reader = pd.read_csv(path, usecols=usecols, dtype=dtype, chunksize=CHUNK, low_memory=False)
    for i, ch in enumerate(reader):
        total += len(ch)
        if item_col is not None:
            ch = ch[ch[item_col].isin(keep_items)]
        if id_col is not None and keep_ids is not None:
            ch = ch[ch[id_col].isin(keep_ids)]
        kept += len(ch)
        if len(ch):
            parts.append(ch)
        if (i + 1) % 20 == 0:
            log(f"  {path.name}: {i+1} chunks, scanned={total:,}, kept={kept:,}")
    if parts:
        return pd.concat(parts, ignore_index=True), total, kept
    return pd.DataFrame(columns=usecols), total, kept


def duration_below(t, v, threshold):
    """相邻采样间隔梯形积分：估计低于阈值的累计时长（分钟）。"""
    if len(t) < 2:
        return 0.0
    dt = np.diff(t)
    below = (v < threshold).astype(float)
    return float(np.sum(dt * (below[:-1] + below[1:]) / 2.0))


def twa(t, v):
    """时间加权平均。"""
    if len(t) == 0:
        return np.nan
    if len(t) == 1:
        return float(v[0])
    dt = np.diff(t)
    return float(np.sum((v[:-1] + v[1:]) / 2.0 * dt) / np.sum(dt))


def slope(t, v):
    """线性回归斜率，至少需要 3 个点。"""
    if len(t) < 3 or np.allclose(t, t[0]):
        return np.nan
    return float(np.polyfit(t, v, 1)[0])


def surgery_type(code):
    if not isinstance(code, str):
        return "other"
    c = code.strip()
    if c.startswith("021"):
        return "cabg"
    if c.startswith(("02Q", "02R")):
        return "valve"
    if c.startswith(("04", "0RG", "0R")):
        return "aortic"
    return "other"


def main():
    # ---------------- 1. 队列 ----------------
    log("读取 operations.csv 并构建队列")
    op = pd.read_csv(DATA / "operations.csv")
    cts = op[op["department"] == "CTS"]
    cohort = cts[
        cts["cpbon_time"].notna()
        & cts["cpboff_time"].notna()
        & (cts["cpboff_time"] > cts["cpbon_time"])
        & (cts["age"] >= 18)
    ].copy()
    cohort["cpb_duration"] = cohort["cpboff_time"] - cohort["cpbon_time"]
    cohort["surgery_type"] = cohort["icd10_pcs"].apply(surgery_type)
    cohort["icu_los"] = cohort["icuout_time"] - cohort["icuin_time"]
    cohort["inhosp_death"] = cohort["inhosp_death_time"].notna().astype(int)
    cohort["bmi"] = cohort["weight"] / (cohort["height"] / 100.0) ** 2

    keep_ops = set(cohort["op_id"].dropna().astype(int))
    keep_subjects = set(cohort["subject_id"].dropna().astype(int))
    log(f"队列 n={len(cohort)}, op_id={len(keep_ops)}, subject_id={len(keep_subjects)}")

    # ---------------- 2. vitals ----------------
    log("扫描 vitals.csv（2.1GB，分块筛选）")
    vit, vit_scan, vit_kept = read_filtered_big(
        DATA / "vitals.csv",
        usecols=["op_id", "chart_time", "item_name", "value"],
        item_col="item_name", keep_items=VITAL_ITEMS,
        id_col="op_id", keep_ids=keep_ops,
        dtype={"op_id": "int64", "chart_time": "float64", "item_name": "str", "value": "float64"},
    )
    log(f"vitals 扫描 {vit_scan:,} 行，保留 {vit_kept:,} 行")
    vit.to_pickle(WORK / "vitals_cohort.pkl")

    # ---------------- 3. labs ----------------
    log("扫描 labs.csv（524MB，分块筛选 creatinine）")
    labs, labs_scan, labs_kept = read_filtered_big(
        DATA / "labs.csv",
        usecols=["subject_id", "chart_time", "item_name", "value"],
        item_col="item_name", keep_items={"creatinine"},
        id_col="subject_id", keep_ids=keep_subjects,
        dtype={"subject_id": "int64", "chart_time": "float64", "item_name": "str", "value": "float64"},
    )
    log(f"labs 扫描 {labs_scan:,} 行，保留肌酐 {labs_kept:,} 行")
    labs.to_pickle(WORK / "labs_creatinine_cohort.pkl")

    # ---------------- 4. ward_vitals ----------------
    log("扫描 ward_vitals.csv（1.1GB，分块筛选）")
    ward, ward_scan, ward_kept = read_filtered_big(
        DATA / "ward_vitals.csv",
        usecols=["subject_id", "chart_time", "item_name", "value"],
        item_col="item_name", keep_items=WARD_ITEMS,
        id_col="subject_id", keep_ids=keep_subjects,
        dtype={"subject_id": "int64", "chart_time": "float64", "item_name": "str", "value": "float64"},
    )
    log(f"ward_vitals 扫描 {ward_scan:,} 行，保留 {ward_kept:,} 行")
    ward.to_pickle(WORK / "ward_cohort.pkl")

    # ---------------- 5. diagnosis ----------------
    log("读取 diagnosis.csv（49MB）并构建合并症矩阵")
    dx = pd.read_csv(DATA / "diagnosis.csv")
    dx = dx[dx["subject_id"].isin(keep_subjects)].copy()
    dx["code3"] = dx["icd10_cm"].astype(str).str[:3]
    dx["code4"] = dx["icd10_cm"].astype(str).str[:4]

    def match_prefix(row):
        c3, c4 = row["code3"], row["code4"]
        hits = []
        for name, prefixes in COMORBIDITY_PREFIX.items():
            if any(c4.startswith(p) for p in prefixes) or any(c3.startswith(p) for p in prefixes):
                hits.append(name)
        return hits

    dx["hits"] = dx.apply(match_prefix, axis=1)
    # 每个 subject 每个合并症的最早记录时间
    dx_ex = dx.explode("hits").dropna(subset=["hits"])
    first_dx = dx_ex.groupby(["subject_id", "hits"])["chart_time"].min().unstack("hits")

    # ---------------- 6. 病例级表 ----------------
    log("生成病例级表 cohort_operations.csv")
    cohort_cols = [
        "op_id", "subject_id", "hadm_id", "age", "sex", "weight", "height", "bmi",
        "asa", "emop", "department", "icd10_pcs", "surgery_type",
        "opstart_time", "opend_time", "cpbon_time", "cpboff_time", "cpb_duration",
        "icuin_time", "icuout_time", "icu_los", "inhosp_death_time", "inhosp_death",
    ]
    cohort[cohort_cols].to_csv(OUT / "cohort_operations.csv", index=False)

    # ---------------- 7. cbro2 特征 ----------------
    log("计算 cbro2 三层特征")
    cb = vit[vit["item_name"] == "cbro2"].copy()
    cb = cb[cb["value"].between(0, 100)]
    cb_all = vit[vit["item_name"] == "cbro2"].copy()
    n_invalid_cb = int((~cb_all["value"].between(0, 100)).sum())

    feat_rows = []
    for op_id, row in cohort.set_index("op_id").iterrows():
        opcb = cb[cb["op_id"] == op_id].sort_values("chart_time")
        t = opcb["chart_time"].to_numpy(float)
        v = opcb["value"].to_numpy(float)
        # 所有方案要求的列均预置为缺失，避免全缺失列在 DataFrame 构造时消失
        rec = {"op_id": op_id, "cbro2_baseline_mean": np.nan, "cbro2_cpb_min": np.nan,
               "cbro2_drop_abs": np.nan, "cbro2_cpb_mean": np.nan, "cbro2_cpb_n": 0,
               "cbro2_cpb_duration": np.nan, "cbro2_below50_duration": np.nan,
               "cbro2_below80baseline_duration": np.nan, "cbro2_drop_slope": np.nan,
               "cbro2_recovery_slope": np.nan}
        if len(t) == 0:
            feat_rows.append(rec)
            continue
        # 基线窗口
        pre = (t >= row["cpbon_time"] - 10) & (t < row["cpbon_time"])
        if pre.sum() >= 3:
            baseline = float(np.mean(v[pre]))
        else:
            post5 = (t >= row["cpbon_time"]) & (t < row["cpbon_time"] + 5)
            baseline = float(np.mean(v[post5])) if post5.sum() >= 1 else np.nan
        rec["cbro2_baseline_mean"] = baseline
        # CPB 窗口
        inw = (t >= row["cpbon_time"]) & (t <= row["cpboff_time"])
        tc, vc = t[inw], v[inw]
        rec["cbro2_cpb_n"] = int(len(tc))
        if len(tc) == 0:
            feat_rows.append(rec)
            continue
        rec["cbro2_cpb_duration"] = float(row["cpboff_time"] - row["cpbon_time"])
        rec["cbro2_cpb_min"] = float(np.min(vc))
        rec["cbro2_cpb_mean"] = float(np.mean(vc))
        if np.isfinite(baseline):
            rec["cbro2_drop_abs"] = float(baseline - np.min(vc))
            rec["cbro2_below80baseline_duration"] = duration_below(tc, vc, 0.8 * baseline)
        rec["cbro2_below50_duration"] = duration_below(tc, vc, 50.0)
        # Layer 3：前 40% / 后 40%
        t0, t1 = row["cpbon_time"], row["cpboff_time"]
        dur = t1 - t0
        first40 = (tc >= t0) & (tc <= t0 + 0.4 * dur)
        last40 = (tc >= t0 + 0.6 * dur) & (tc <= t1)
        rec["cbro2_drop_slope"] = slope(tc[first40], vc[first40])
        rec["cbro2_recovery_slope"] = slope(tc[last40], vc[last40])
        feat_rows.append(rec)
    feat = pd.DataFrame(feat_rows)
    feat["cbro2_trajectory_group"] = np.nan  # Layer 3 降级：不分组
    feat.to_csv(OUT / "cbro2_cpb_features.csv", index=False)

    # ---------------- 8. 肌酐 & AKI ----------------
    log("计算基线肌酐、术后肌酐序列与 KDIGO-AKI")
    cr = labs.copy().rename(columns={"value": "creatinine"})
    # 基线：术前 7 天内最接近 opstart 的一次
    # 同一患者可能有多次手术，用 subject 级锚点（最早 opstart / 最晚 opend）
    subj_anchor = cohort.groupby("subject_id").agg(
        opstart_time=("opstart_time", "min"),
        opend_time=("opend_time", "max"),
        weight=("weight", "first"),
    ).reset_index()
    baseline_rows = []
    for sid, opstart, opend, wt in subj_anchor.itertuples(index=False):
        sc = cr[cr["subject_id"] == sid]
        pre = sc[(sc["chart_time"] >= opstart - 7 * 1440) & (sc["chart_time"] < opstart)]
        if len(pre):
            closest = pre.loc[(pre["chart_time"] - opstart).abs().idxmin()]
            baseline_rows.append({"subject_id": sid, "baseline_cr": closest["creatinine"],
                                  "baseline_cr_time": closest["chart_time"]})
        else:
            baseline_rows.append({"subject_id": sid, "baseline_cr": np.nan, "baseline_cr_time": np.nan})
    baseline = pd.DataFrame(baseline_rows)
    cr = cr.merge(baseline, on="subject_id", how="left")
    cr = cr.merge(subj_anchor[["subject_id", "opend_time"]], on="subject_id", how="left")
    cr["postop_7d"] = ((cr["chart_time"] >= cr["opend_time"]) &
                       (cr["chart_time"] <= cr["opend_time"] + 7 * 1440)).astype(int)
    cr[["subject_id", "chart_time", "creatinine", "baseline_cr", "baseline_cr_time", "postop_7d"]].to_csv(
        OUT / "labs_creatinine.csv", index=False)

    # 尿量表
    uo = ward[ward["item_name"] == "uo"].copy().rename(columns={"value": "uo"})
    uo = uo.merge(subj_anchor[["subject_id", "opend_time", "weight"]], on="subject_id", how="left")
    uo["postop_7d"] = ((uo["chart_time"] >= uo["opend_time"]) &
                       (uo["chart_time"] <= uo["opend_time"] + 7 * 1440)).astype(int)
    uo[["subject_id", "chart_time", "uo", "weight", "postop_7d"]].to_csv(
        OUT / "ward_urine_output.csv", index=False)

    # ward 二分类结局（subject 级，锚点取最晚 opend）
    outcomes = []
    for sid, opstart, opend, wt in subj_anchor.itertuples(index=False):
        row = {"subject_id": sid}
        for item, name in [("crrt", "crrt_ever"), ("vent", "vent_ever"),
                           ("ecmo", "ecmo_ever"), ("iabp", "iabp_ever")]:
            sub = ward[(ward["subject_id"] == sid) & (ward["item_name"] == item) &
                       (ward["chart_time"] >= opend) & (ward["value"] == 1)]
            row[name] = int(len(sub) > 0)
        outcomes.append(row)
    ward_out = pd.DataFrame(outcomes)
    ward_out = ward_out.merge(cohort[["subject_id", "inhosp_death", "icu_los"]].drop_duplicates("subject_id"),
                              on="subject_id", how="left")
    ward_out.to_csv(OUT / "ward_outcomes.csv", index=False)

    # AKI 判定（按 op_id 级别，同一 subject 多次手术分别判定）
    aki_rows = []
    for op_id, row in cohort.set_index("op_id").iterrows():
        sid, opstart, opend, wt = row["subject_id"], row["opstart_time"], row["opend_time"], row["weight"]
        sc = cr[(cr["subject_id"] == sid) & (cr["chart_time"] >= opend) &
                (cr["chart_time"] <= opend + 7 * 1440)]["creatinine"].dropna().sort_index()
        base = baseline.loc[baseline["subject_id"] == sid, "baseline_cr"].values
        base = float(base[0]) if len(base) else np.nan
        aki = {"op_id": op_id, "subject_id": sid, "baseline_cr": base,
               "postop_cr_n": int(len(sc))}
        crit_48h, crit_15x, crit_uo = False, False, False
        if len(sc) >= 1 and np.isfinite(base) and base > 0:
            times = cr[(cr["subject_id"] == sid) & (cr["chart_time"] >= opend) &
                       (cr["chart_time"] <= opend + 7 * 1440)].loc[sc.index, "chart_time"].to_numpy()
            vals = sc.to_numpy()
            crit_15x = bool(np.any(vals >= 1.5 * base))
            # KDIGO 48h 标准：术后 48 小时内肌酐较基线升高 >= 0.3 mg/dL
            within48 = (times - opstart) <= 48 * 60
            if np.any(within48):
                crit_48h = bool(np.any(vals[within48] >= base + 0.3))
            # 或 48 小时内任意两次测量升高 >= 0.3 mg/dL
            for i in range(len(vals)):
                for j in range(i + 1, len(vals)):
                    if times[j] - times[i] <= 48 * 60 and vals[j] - vals[i] >= 0.3:
                        crit_48h = True
        # 尿量标准：连续 6 小时 uo < 0.5 mL/kg/h（近似：连续记录间隔<=90min，跨度>=5h）
        su = uo[(uo["subject_id"] == sid) & (uo["chart_time"] >= opend) &
                (uo["chart_time"] <= opend + 7 * 1440)].sort_values("chart_time")
        if len(su) >= 6 and np.isfinite(wt) and wt > 0:
            thr = 0.5 * wt
            arr = su["uo"].to_numpy()
            tt = su["chart_time"].to_numpy()
            run = 0
            for k in range(len(arr)):
                if np.isfinite(arr[k]) and arr[k] < thr:
                    run += 1
                    if run >= 6 and tt[k] - tt[k - 5] >= 300:
                        crit_uo = True
                        break
                else:
                    run = 0
        aki.update({"criterion_48h": int(crit_48h), "criterion_15x": int(crit_15x),
                    "criterion_uo": int(crit_uo)})
        determinable = (len(sc) > 0 and np.isfinite(base)) or len(su) >= 6
        aki["aki_determinable"] = int(determinable)
        aki["aki"] = int(crit_48h or crit_15x or crit_uo) if determinable else np.nan
        aki_rows.append(aki)
    aki_df = pd.DataFrame(aki_rows)
    aki_df.to_csv(OUT / "aki_outcomes.csv", index=False)

    # ---------------- 9. 合并症矩阵 ----------------
    log("生成合并症矩阵 diagnosis_comorbidity_matrix.csv")
    cm_rows = []
    for sid in cohort["subject_id"].unique():
        opstart_min = float(cohort.loc[cohort["subject_id"] == sid, "opstart_time"].min())
        row = {"subject_id": sid}
        for name in COMORBIDITY_PREFIX:
            first_time = first_dx.loc[sid, name] if (sid in first_dx.index and name in first_dx.columns) else np.nan
            row[name] = int(pd.notna(first_time) and first_time < opstart_min)
        cm_rows.append(row)
    cm = pd.DataFrame(cm_rows)
    cm.to_csv(OUT / "diagnosis_comorbidity_matrix.csv", index=False)

    # ---------------- 10. 术中协变量 ----------------
    log("提取术中协变量（bt/rbc/ffp/nepi/epii/art_mbp）")
    inv_rows = []
    for op_id, row in cohort.set_index("op_id").iterrows():
        sub = vit[vit["op_id"] == op_id]
        t0, t1 = row["cpbon_time"], row["cpboff_time"]
        rec = {"op_id": op_id}
        for item, name in [("bt", "bt_min_cpb"), ("rbc", "rbc_total"),
                           ("ffp", "ffp_total"), ("nepi", "nepi_total"),
                           ("epii", "epii_total"), ("art_mbp", "art_mbp_twa_cpb")]:
            s = sub[sub["item_name"] == item].sort_values("chart_time")
            if item == "bt":
                inw = s[(s["chart_time"] >= t0) & (s["chart_time"] <= t1)]
                rec[name] = float(inw["value"].min()) if len(inw) else np.nan
            elif item == "art_mbp":
                # 伪值规则：art_mbp = 6 mmHg 为换能器伪值，仅保留 20–200 mmHg
                inw = s[(s["chart_time"] >= t0) & (s["chart_time"] <= t1)]
                inw = inw[inw["value"].between(20, 200)]
                tt = inw["chart_time"].to_numpy(float)
                vv = inw["value"].to_numpy(float)
                rec[name] = twa(tt, vv) if len(tt) else np.nan
                rec["map_min_cpb"] = float(np.min(vv)) if len(vv) else np.nan
                rec["map_n_cpb"] = int(len(vv))
                rec["map_below55_duration"] = duration_below(tt, vv, 55.0) if len(tt) > 1 else np.nan
            else:
                rec[name] = float(s["value"].sum()) if len(s) else 0.0
        inv_rows.append(rec)
    inv = pd.DataFrame(inv_rows)
    inv.to_csv(OUT / "intraop_covariates.csv", index=False)

    # ---------------- 11. 可行性核查 ----------------
    log("执行第 9 节可行性核查清单")
    cpb_dur_med = float(cohort["cpb_duration"].median())
    time_unit = "minutes" if 60 <= cpb_dur_med <= 300 else ("seconds" if 3600 <= cpb_dur_med <= 18000 else "unknown")
    n_cpb_valid = int((feat["cbro2_cpb_n"] >= 1).sum())
    n_cpb_ge10 = int((feat["cbro2_cpb_n"] >= 10).sum())
    n_cpb_ge3 = int((feat["cbro2_cpb_n"] >= 3).sum())
    n_aki_det = int(aki_df["aki_determinable"].sum())
    n_uo_det = int((aki_df["criterion_uo"] == 1).sum() + (aki_df["postop_cr_n"] == 0).sum())
    n_bt = int(inv["bt_min_cpb"].notna().sum())
    # 疑似停循环亚组
    bt_low = set(inv.loc[inv["bt_min_cpb"] < 20, "op_id"])
    dur_p80 = float(cohort["cpb_duration"].quantile(0.8))
    dur_high = set(cohort.loc[cohort["cpb_duration"] >= dur_p80, "op_id"])
    suspect = bt_low | dur_high
    if n_cpb_valid < 200:
        decision = "降级：有效例数<200 → 描述性+假设生成，不做 Layer 3，不做多变量调整"
    elif n_cpb_valid < 500:
        decision = "主分析 Layer 1–2，协变量≤10，Layer 3 仅描述"
    else:
        decision = "按方案完整执行，Layer 3 视采样点分布决定"

    feasibility = {
        "time_unit_check": {"cpb_duration_median": cpb_dur_med, "inferred_unit": time_unit},
        "cohort_n": len(cohort),
        "checks": [
            {"item": 1, "name": "cpbon/cpboff 时间单位", "result": time_unit, "impact": "决定时间窗换算"},
            {"item": 2, "name": "CTS+CPB非空+成人例数", "result": len(cohort), "impact": "决定样本量"},
            {"item": 3, "name": "CPB窗内cbro2有效例数", "result": n_cpb_valid, "impact": "决定Layer1-2可行性"},
            {"item": 4, "name": "每例cbro2采样点>=3 / >=10", "result": {"ge3": n_cpb_ge3, "ge10": n_cpb_ge10}, "impact": "决定Layer3可行性"},
            {"item": 5, "name": "术后7天肌酐可判定AKI例数", "result": n_aki_det, "impact": "决定主要结局可行性"},
            {"item": 6, "name": "尿量记录可判定AKI例数", "result": int((aki_df["criterion_uo"] == 1).sum()), "impact": "补充结局"},
            {"item": 7, "name": "icd10_pcs可解析手术类型", "result": int((cohort["surgery_type"] != "other").sum()), "impact": "手术类型协变量"},
            {"item": 8, "name": "基线肌酐（术前7天）可及例数", "result": int(baseline["baseline_cr"].notna().sum()), "impact": "AKI基线"},
            {"item": 9, "name": "vitals.bt在CPB窗内可及例数", "result": n_bt, "impact": "低温协变量"},
            {"item": 10, "name": "疑似停循环亚组例数", "result": len(suspect), "impact": "探索性分析规模"},
        ],
        "cbro2_invalid_values_excluded": n_invalid_cb,
        "cbro2_cpb_point_count_distribution": feat["cbro2_cpb_n"].describe().to_dict(),
        "aki_incidence_determinable": float(aki_df.loc[aki_df["aki_determinable"] == 1, "aki"].mean()) if n_aki_det else None,
        "downgrade_decision": decision,
    }
    with open(OUT / "feasibility_report.json", "w", encoding="utf-8") as f:
        json.dump(feasibility, f, ensure_ascii=False, indent=2, default=str)

    # ---------------- 12. 主分析底表 ----------------
    log("合并生成主分析底表 analysis_master.csv")
    master = cohort.merge(feat, on="op_id", how="left")
    master = master.merge(inv, on="op_id", how="left")
    master = master.merge(aki_df, on=["op_id", "subject_id"], how="left")
    master = master.merge(cm, on="subject_id", how="left")
    master = master.merge(ward_out.drop(columns=["inhosp_death", "icu_los"]), on="subject_id", how="left")
    master.to_csv(OUT / "analysis_master.csv", index=False)

    log("完成。输出目录：" + str(OUT))
    print(json.dumps(feasibility, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
