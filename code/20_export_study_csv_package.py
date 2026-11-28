# -*- coding: utf-8 -*-
"""把本研究实际使用的原始数据与衍生表整理为独立 CSV 数据集包。

输出目录：data/cbro2_cpb/研究用CSV数据集/
可重复运行；不会修改 INSPIRE 原始 CSV。
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/irohwg/Downloads/Python-INSPIRE_reproducibility")
SRC = ROOT / "data" / "cbro2_cpb"
WORK = ROOT / "work_cbro2"
OUT = SRC / "研究用CSV数据集"
ORIG = Path("/Users/irohwg/Downloads/inspire-a-publicly-available-research-dataset-for-perioperative-medicine-1.4.2")

OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 1. 复制已有整理表
COPY_MAP = {
    "analysis_master.csv": "01_主分析表_手术级.csv",
    "cohort_operations.csv": "02_队列基线_手术级.csv",
    "intraop_covariates.csv": "05_术中暴露与协变量_手术级.csv",
    "cbro2_cpb_features.csv": "06_脑氧饱和度CPB特征_手术级.csv",
    "labs_creatinine.csv": "07_肌酐检验原始记录.csv",
    "ward_urine_output.csv": "08_病房尿量原始记录.csv",
    "aki_outcomes.csv": "09_AKI判定与结局_手术级.csv",
    "ward_outcomes.csv": "10_病房结局_患者级.csv",
    "diagnosis_comorbidity_matrix.csv": "11_合并症矩阵_患者级.csv",
    "map_quality_precheck.csv": "12_主要终点核查指标.csv",
}
for src, dst in COPY_MAP.items():
    shutil.copy2(SRC / src, OUT / dst)

# ---------------------------------------------------------------- 2. 生命体征原始记录
vit = pd.read_pickle(WORK / "vitals_cohort.pkl")
cohort = pd.read_csv(SRC / "cohort_operations.csv")
op2sub = cohort.set_index("op_id")["subject_id"].to_dict()
vit["subject_id"] = vit["op_id"].map(op2sub)
vit = vit[["op_id", "subject_id", "chart_time", "item_name", "value"]]
vit = vit.sort_values(["op_id", "chart_time", "item_name"]).reset_index(drop=True)
vit.to_csv(OUT / "03_生命体征原始记录_研究队列.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 3. CPB 窗内 MAP 逐读数明细
cpb = cohort.set_index("op_id")[["cpbon_time", "cpboff_time"]]
mbp = vit[vit["item_name"] == "art_mbp"].copy()
mbp = mbp[mbp["op_id"].isin(cpb.index)]
mbp = mbp.join(cpb, on="op_id")
inw = (mbp["chart_time"] >= mbp["cpbon_time"]) & (mbp["chart_time"] <= mbp["cpboff_time"])
mbp = mbp.loc[inw].copy()
mbp["cpb_minute"] = mbp["chart_time"] - mbp["cpbon_time"]
mbp = mbp.rename(columns={"value": "art_mbp"})
mbp["value_status"] = "valid_20_200"
mbp.loc[mbp["art_mbp"] < 20, "value_status"] = "excluded_lt20"
mbp.loc[mbp["art_mbp"] > 200, "value_status"] = "excluded_gt200"
mbp["flag_eq52"] = (mbp["art_mbp"] == 52).astype(int)
mbp["flag_lt55"] = (mbp["art_mbp"] < 55).astype(int)
mbp["used_in_analysis"] = (mbp["value_status"] == "valid_20_200").astype(int)
mbp["flag_below20_all"] = (mbp["art_mbp"] < 20).astype(int)
mbp = mbp.sort_values(["op_id", "chart_time"]).reset_index(drop=True)
mbp["reading_index_in_case"] = mbp.groupby("op_id").cumcount() + 1
mbp = mbp[[
    "op_id", "subject_id", "chart_time", "cpb_minute", "art_mbp",
    "value_status", "used_in_analysis", "flag_eq52", "flag_lt55",
    "flag_below20_all", "reading_index_in_case",
]]
mbp.to_csv(OUT / "04_CPB窗内MAP读数明细.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 4. 数据字典
schema = pd.read_csv(ORIG / "schema.csv")
schema["Table"] = schema["Table"].ffill()
schema_map = {
    (r["Table"], r["Variable"]): (r["Type"], r["Description"])
    for _, r in schema.iterrows()
}
# 衍生变量说明
CUSTOM = {
    "surgery_type": "由 ICD-10-PCS 前缀推断的手术类型：cabg/valve/aortic/other",
    "cpb_duration": "CPB 时长（分钟）= cpboff_time − cpbon_time",
    "bmi": "体重指数 = weight / (height/100)^2",
    "icu_los": "ICU 住院时长（分钟）= icuout_time − icuin_time",
    "inhosp_death": "院内死亡（1=是）",
    "cbro2_baseline_mean": "CPB 前脑氧饱和度基线均值",
    "cbro2_cpb_min": "CPB 窗内脑氧饱和度最低值",
    "cbro2_drop_abs": "基线均值减 CPB 窗内最低值的绝对降幅",
    "cbro2_cpb_mean": "CPB 窗内脑氧饱和度均值",
    "cbro2_cpb_n": "CPB 窗内有效脑氧饱和度读数个数",
    "cbro2_cpb_duration": "CPB 窗内脑氧饱和度覆盖时长（分钟）",
    "cbro2_below50_duration": "CPB 窗内脑氧饱和度 <50% 的累计时长（分钟）",
    "cbro2_below80baseline_duration": "CPB 窗内脑氧饱和度低于基线 80% 的累计时长（分钟）",
    "cbro2_drop_slope": "CPB 窗内脑氧饱和度下降斜率",
    "cbro2_recovery_slope": "CPB 后脑氧饱和度恢复斜率",
    "cbro2_trajectory_group": "脑氧饱和度轨迹分组（可行性不足，未用于主论文）",
    "bt_min_cpb": "CPB 窗内最低体温（°C）",
    "rbc_total": "术中红细胞输注总量（U）",
    "ffp_total": "术中新鲜冰冻血浆输注总量",
    "nepi_total": "术中去甲肾上腺素累计量",
    "epii_total": "术中肾上腺素累计量",
    "art_mbp_twa_cpb": "CPB 窗内有创平均动脉压时间加权平均值（mmHg），梯形积分",
    "map_min_cpb": "CPB 窗内最低有效有创平均动脉压（mmHg）",
    "map_n_cpb": "CPB 窗内有效有创平均动脉压读数个数",
    "map_below55_duration": "CPB 窗内 MAP<55 mmHg 累计时长（分钟），梯形积分；等于 52 mmHg 停留时长",
    "baseline_cr": "术前 7 天内最接近手术的肌酐值（mg/dL）",
    "postop_cr_n": "术后 7 天肌酐测量次数",
    "criterion_48h": "KDIGO 48 小时内肌酐升高 ≥0.3 mg/dL（1=满足）",
    "criterion_15x": "KDIGO 肌酐 ≥基线 1.5 倍（1=满足）",
    "criterion_uo": "KDIGO 尿量 <0.5 mL/kg/h 持续 6 小时（1=满足；本数据恒为 0）",
    "aki_determinable": "术后 7 天 AKI 是否可判定（1=是）",
    "aki": "术后 7 天 KDIGO-AKI（1=是）",
    "creatinine": "肌酐测量值（mg/dL）",
    "baseline_cr_time": "所用基线肌酐对应的 chart_time",
    "postop_7d": "该记录是否位于术后 7 天窗口内（1=是）",
    "uo": "尿量记录（mL/kg/h）",
    "weight": "体重（kg）；原始 schema 定义为术前体重",
    "crrt_ever": "是否曾接受连续肾脏替代治疗（1=是）",
    "vent_ever": "是否曾接受机械通气（1=是）",
    "ecmo_ever": "是否曾接受 ECMO（1=是）",
    "iabp_ever": "是否曾接受主动脉内球囊反搏（1=是）",
    "chart_time": "相对时间（分钟），与 operations 中各时间锚点同一时基",
    "cpb_minute": "该 MAP 读数相对 cpbon_time 的分钟数",
    "value_status": "伪值过滤结果：valid_20_200 / excluded_lt20 / excluded_gt200",
    "used_in_analysis": "是否进入主分析暴露计算（1=是）",
    "flag_eq52": "读数是否等于 52 mmHg（1=是；疑似设备下限值）",
    "flag_lt55": "原始读数是否 <55 mmHg（1=是，未过滤）",
    "flag_below20_all": "原始读数是否 <20 mmHg（1=是）",
    "reading_index_in_case": "该读数在 OP 内的时间顺序编号",
}
COMORBID = {
    "hypertension": "高血压合并症（ICD-10 I10–I15）",
    "diabetes": "糖尿病合并症（ICD-10 E10–E14）",
    "cad": "冠心病（ICD-10 I20–I25）",
    "heart_failure": "心力衰竭（ICD-10 I50）",
    "afib": "心房颤动（ICD-10 I48）",
    "valvular_disease": "瓣膜病合并症",
    "cerebrovascular": "脑血管病合并症",
    "aortic_aneurysm": "主动脉瘤合并症",
    "peripheral_vascular": "外周血管病合并症",
    "ckd": "慢性肾脏病合并症",
    "copd": "慢性阻塞性肺病合并症",
    "pneumonia": "肺炎合并症",
    "malignancy": "恶性肿瘤合并症",
}
CUSTOM.update(COMORBID)

TABLE_NAME = {
    "01_主分析表_手术级.csv": "主分析表（手术级，全部变量合并）",
    "02_队列基线_手术级.csv": "队列基线与手术时间锚点",
    "03_生命体征原始记录_研究队列.csv": "生命体征原始记录（研究队列全部 OP）",
    "04_CPB窗内MAP读数明细.csv": "CPB 窗内 MAP 逐读数明细与伪值标记",
    "05_术中暴露与协变量_手术级.csv": "术中暴露与协变量",
    "06_脑氧饱和度CPB特征_手术级.csv": "脑氧饱和度 CPB 特征（可行性评估）",
    "07_肌酐检验原始记录.csv": "肌酐检验原始记录与 AKI 基线锚点",
    "08_病房尿量原始记录.csv": "病房尿量原始记录",
    "09_AKI判定与结局_手术级.csv": "AKI 判定过程与结局",
    "10_病房结局_患者级.csv": "术后支持治疗与死亡结局",
    "11_合并症矩阵_患者级.csv": "ICD-10 合并症矩阵",
    "12_主要终点核查指标.csv": "主要终点交叉核查指标（23 项 PASS）",
}
SOURCE_TABLE = {
    "01_主分析表_手术级.csv": "多表合并衍生",
    "02_队列基线_手术级.csv": "operations.csv",
    "03_生命体征原始记录_研究队列.csv": "vitals.csv",
    "04_CPB窗内MAP读数明细.csv": "vitals.csv + operations.csv",
    "05_术中暴露与协变量_手术级.csv": "vitals.csv",
    "06_脑氧饱和度CPB特征_手术级.csv": "vitals.csv",
    "07_肌酐检验原始记录.csv": "labs.csv",
    "08_病房尿量原始记录.csv": "ward_vitals.csv",
    "09_AKI判定与结局_手术级.csv": "labs.csv + ward_vitals.csv",
    "10_病房结局_患者级.csv": "ward_vitals.csv + operations.csv",
    "11_合并症矩阵_患者级.csv": "diagnosis.csv",
    "12_主要终点核查指标.csv": "code/11 + code/12 核查输出",
}

rows = []
for fname, tname in TABLE_NAME.items():
    p = OUT / fname
    cols = pd.read_csv(p, nrows=0).columns.tolist()
    for col in cols:
        dtype, desc = schema_map.get(("vitals", col), schema_map.get(("operations", col), (None, None)))
        if col in CUSTOM:
            desc = CUSTOM[col]
        if desc is None:
            desc = "本研究整理/衍生字段，详见 README 与 Methods"
        rows.append({
            "文件": fname,
            "表内容": tname,
            "字段": col,
            "来源表": SOURCE_TABLE[fname],
            "原始类型或格式": dtype or "—",
            "定义说明": desc,
        })
dict_df = pd.DataFrame(rows)
dict_df.insert(0, "序号", range(1, len(dict_df) + 1))
dict_df.to_csv(OUT / "00_数据字典.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 5. README
counts = {}
for fname in TABLE_NAME:
    counts[fname] = sum(1 for _ in open(OUT / fname, encoding="utf-8-sig")) - 1

lines = [
    "# 研究用 CSV 数据集包",
    "",
    "本研究（INSPIRE v1.4.2 公开围术期数据库，CPB 期 MAP 暴露的数据质量、可及性与指标一致性）实际使用的原始数据与衍生表。所有文件均为 UTF-8 CSV，可用 `pandas.read_csv` 直接读取。",
    "",
    "## 队列定义",
    "",
    "- 来源：INSPIRE v1.4.2（`department = CTS`、`cpbon_time`/`cpboff_time` 非空且 `cpboff_time > cpbon_time`、`age ≥ 18`）。",
    "- 规模：2,512 例手术（2,404 名患者）。",
    "- 分析单位：`op_id`（手术级）；患者级基线按 `subject_id` 聚合。",
    "- 数据使用遵守 INSPIRE `LICENSE.txt`：仅限研究，不尝试重识别，不对外传输可识别原始数据。",
    "",
    "## 文件清单",
    "",
    "| 文件 | 行数 | 内容 |",
    "|---|---:|---|",
]
for fname, tname in TABLE_NAME.items():
    lines.append(f"| `{fname}` | {counts[fname]:,} | {tname} |")
lines += [
    f"| `00_数据字典.csv` | {len(dict_df):,} | 逐字段定义与来源 |",
    "",
    "## 关键变量说明",
    "",
    "- `art_mbp_twa_cpb`：CPB 窗内 MAP 时间加权平均值（mmHg），对相邻有效读数做梯形积分。",
    "- `map_below55_duration`：CPB 窗内 MAP<55 mmHg 累计时长（分钟）；逐值审计显示其等价于「MAP 停留在 52 mmHg 的时长」。",
    "- `value_status` / `used_in_analysis`：伪值过滤标记。主分析剔除 `<20` 与 `>200`，保留 `=52`；敏感性分析额外剔除 `=52`。",
    "- 口径说明：CPB 窗内 MAP 读数共 **123,949** 条（论文表 3 的分母），其中有效读数 **122,397** 条，排除 `<20` 的 1,552 条；各例有效读数中位数 43 条。",
    "- `aki`：术后 7 天 KDIGO-AKI；本数据中尿量标准无病例满足，实际由肌酐标准驱动。主表 2,512 例中 AKI 事件 1,312 例；AKI 可判定 2,441 例中 1,312 例；论文验证集（暴露可计算且协变量完整）n=2,439、事件 1,310 例。",
    "- `cpb_minute`：MAP 读数相对 CPB 起始的分钟数，便于重建时间窗。",
    "",
    "## 复现方式",
    "",
    "1. `code/10_extract_cbro2_cpb.py`：从 INSPIRE 原始 CSV 提取队列、原始记录与衍生表。",
    "2. `code/11_map_quality_precheck.py`：主要终点预核查。",
    "3. `code/12_results_full_analysis.py`：完整结果与敏感性分析。",
    "4. `code/20_export_study_csv_package.py`：生成本数据集包（本脚本）。",
    "",
    "衍生结果与论文正文见 `data/cbro2_cpb/投稿初稿_MAP暴露数据质量与指标一致性.md` 与 `output/docx_20261127_2248/stage3/`。",
    "",
]
(OUT / "README_数据整理说明.md").write_text("\n".join(lines), encoding="utf-8")

print(f"CSV 数据集包已生成：{OUT}")
for fname in sorted(OUT.iterdir()):
    print(f"  {fname.name:45s} {fname.stat().st_size/1024:10.1f} KB")
