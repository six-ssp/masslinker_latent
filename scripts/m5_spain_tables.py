"""Render only aggregate score_panel results. Reads no inputs from disk."""
from math import isfinite


PANELS = ("POLAR", "APOLAR", "HILIC")
MODELS = {
    "a0_ref10": "A0 · 10 份",
    "a0_ref5": "A0 · 5 份",
    "a0_single": "A0 · 单谱",
    "z_g": "通路 gate",
    "z_b_ref10": "全谱 · 10 份",
    "z_b_ref5": "全谱 · 5 份",
    "z_b_single": "全谱 · 单谱",
    "ml_single": "原窗 ML · 单谱",
    "ml_batch": "原窗 ML · 批参照",
}
SUBSETS = {
    "agree": "两轨一致", "conflict": "两轨冲突",
    "low": "低边界", "middle": "中边界", "high": "高边界",
    "ge25": "中或高", "agree25": "一致且中或高", "agree50": "一致且高",
}
ARMS = {
    "real_card": "真实卡", "full_swap": "整卡换", "attrib_rag_swap": "归因与文献换",
    "zeroed_card": "清零卡", "numbers_only_no_rag": "仅数字",
}
LEVELS = {"raw": "原始", "guarded": "门卫通过", "released": "非暂缓放行"}
METRICS = ("AUC", "ACC (%)", "BA (%)")
DELTAS = ("ΔAUC", "ΔACC (百分点)", "ΔBA (百分点)")


def _number(value, *, percent=False, signed=False):
    if value is None:
        return "—"
    value = float(value)
    if not isfinite(value):
        raise ValueError("nonfinite aggregate")
    digits = 2 if percent else 4
    value = round(value * (100 if percent else 1), digits) + 0.
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:.{digits}f}"


def _interval(value, bounds, *, percent=False, signed=False, draws=5000):
    if value is None:
        return "—"
    x, lo, hi = (_number(v, percent=percent, signed=signed) for v in (value, *bounds))
    note = f"（{int(draws)} 次）" if draws != 5000 else ""
    return f"{x} [{lo}, {hi}]{note}"


def _estimate(row, name, *, signed=False):
    return _interval(row[name], row["ci"][name], signed=signed,
                     percent=name in ("acc", "ba", "positive_rate"),
                     draws=row["valid_draws"][name])


def _metrics(row, *, diff=False):
    return [_estimate(row, k, signed=diff) for k in ("auc", "acc", "ba")]


def _table(columns, rows):
    lines = [columns, ["---"] * len(columns), *rows]
    if any(len(row) != len(columns) for row in lines):
        raise ValueError("column mismatch")
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def _coverage(row, total):
    return f"{int(row['n'])}/{int(total)} ({_number(row['coverage'], percent=True)}%)"


def render(panels):
    """Return a Markdown section for the three locked evaluation panels."""
    if set(panels) != set(PANELS):
        raise ValueError("three distinct panels required")
    inventory, scores, deltas, subsets, shifts = [], [], [], [], []
    for name in PANELS:
        data = panels[name]
        if (data["panel"], data["seed"], data["draws"]) != (name, 76085, 5000):
            raise ValueError("incorrect panel or bootstrap settings")
        n = data["counts"]
        total = n["baseline"]
        if n["pre"] + n["control"] != total:
            raise ValueError("incorrect baseline denominator")
        time = data["time"]
        temporal = _interval(time["auc"], time["ci"], draws=time["valid_draws"])
        reason = {None: "", "no_trusted_header_time_or_order": "无可信时间或顺序",
                  "only_one_class_with_time": "仅一类有时间",
                  "incomplete_time_coverage": "仅部分有时间"}[time["reason"]]
        inventory.append([name, n["pre"], n["control"], total, n["post"],
                          f"{int(time['available'])}/{total}", (temporal+" "+reason).strip()])
        for model, label in MODELS.items():
            row = data["models"][model]
            if row["calls"] != total or row["scored"] != total:
                raise ValueError("incomplete quantitative baseline")
            scores.append([name, label, *_metrics(row), _estimate(row, "positive_rate")])
            if model != "a0_ref10":
                diff = data["main_minus"][model]
                deltas.append([name, label, *_metrics(diff, diff=True)])
            if n["post"]:
                change = data["longitudinal"][model]
                p = change["mw_p"]
                shifts.append([
                    name, label, _number(change["mean_pre"]), _number(change["mean_post"]),
                    _estimate(change, "mean_shift", signed=True),
                    _estimate(change, "median_shift", signed=True),
                    "<0.0001" if p < .0001 else _number(p),
                ])
        for k, label in SUBSETS.items():
            row = data["selective"][k]
            subsets.append([name, label, _coverage(row, total), *_metrics(row)])

    primary = panels["POLAR"]
    swaps, drops = [], []
    for method, label in (("both", "双轨同步"), ("gate_only", "仅通路"), ("bins_only", "仅全谱")):
        for k in ("0", "1", "2", "mean"):
            row = primary["swaps"][method][k]
            run = "三轮平均" if k == "mean" else str(int(k)+1)
            swaps.append([label, run, *_metrics(row["metrics"])])
            drops.append([label, run, *_metrics(row["drop"], diff=True)])

    language, mismatch = [], []
    total = primary["counts"]["baseline"]
    for arm, arm_label in ARMS.items():
        for level, level_label in LEVELS.items():
            row = primary["qwen"][arm][level]
            language.append([arm_label, level_label, _coverage(row, total),
                             f"{row['scored']} / {row['calls']}", *_metrics(row)])
    for k, label in LEVELS.items():
        row = primary["full_swap_common"][k]
        mismatch.append([label, "各自可评", *_metrics(primary["full_swap_drop"][k], diff=True)])
        mismatch.append([label, f"共同可评 {int(row['n'])}/{total}",
                         *_metrics(row["drop"], diff=True)])

    sections = [
        "## 一次性拆封计分",
        "### 评测范围与采集时间负对照",
        "计数单位为排除访视冲突后的目录级唯一技术样本，未经过医院受试者台账核验。"
        "POLAR 为主评测面，APOLAR 与 HILIC 为次级面，三者分别计分。"
        "基线 N 只含 PRE 与 CONTROL，PRE 为阳性。采集时间负对照按时间由早到晚或可信采集顺序升序计算 AUC，"
        "不以文件名代替采集时间。",
        _table(["评测面", "PRE", "CONTROL", "基线 N", "POST", "时间可用 n/N", "采集时间 AUC"], inventory),
        "方括号为 95% 百分位区间。各面独立按基线类别分层有放回重抽 5,000 次，种子 76085。"
        "同一评测面内各读出和反作弊对照共用每次抽中的样本，逐轮计算差值。"
        "区间以已锁定模型、参照与换值为条件，未校正多重比较。"
        "若重抽后子集为空或缺少一类，相应指标仅使用可计算的重抽轮次，少于 5,000 次时在区间后标出。"
        "“—”表示该指标无法计算。",
        "### 完整基线与配对差值",
        "各行使用该面全部 N 份基线。参照轨在每份样本上汇总 20 次非自身参照，再按固定切点判别。"
        "AUC 对并列得分计半分，ACC 为正确率，BA 为两类召回率的均值。",
        _table(["评测面", "读出", *METRICS, "判阳率 (%)"], scores),
        "下表用同面 10 份参照 A0 减去对应读出。正值表示主轨指标更高。",
        _table(["评测面", "对照", *DELTAS], deltas),
        "### 10 份参照 A0 的选择性预测",
        "按通路与全谱边距是否同侧区分一致和冲突。A0 绝对值低于 0.25 为低，"
        "从 0.25 到不足 0.50 为中，达到 0.50 为高。各行只对保留的 n 份计分，部分子集相互重叠。",
        _table(["评测面", "保留条件", "覆盖 n/N", *METRICS], subsets),
        "### POLAR 预测端换值",
        "主面基线样本与非空位置固定。双轨同步是两路同时换值，两个单轨对照沿用同次置换并保留另一轨原值。"
        "三轮平均是三次指标的均值，重抽时也逐轮取均值。",
        _table(["换值范围", "轮次", *METRICS], swaps),
        "下表用原始 10 份参照 A0 减去换值后指标。正值表示换值后下降。",
        _table(["换值范围", "轮次", *DELTAS], drops),
        "### 术后与术前的组间偏移",
        "沿用各面 PRE 和 POST 的全部技术样本，不含 CONTROL。以各读出的边距为单位，"
        "差值方向为 POST 减 PRE。两组分别重抽 5,000 次，P 值来自双侧 Mann–Whitney U 渐近检验，含并列修正。"
        "无法确定同人配对。潜在受试者重叠会影响独立组估计，不据此推断个体术后变化。",
        _table(["评测面", "读出", "PRE 均值", "POST 均值", "均值差", "中位数差", "P"], shifts)
        if shifts else "无可用 POST 样本。",
        "### POLAR 的 Qwen 还原与整卡错配",
        "原始层保留全部输入，门卫通过层包含合规暂缓，非暂缓放行层只保留门卫通过且给出一致分级的回答。"
        "AUC 仅使用实际输出的连续数值，ACC 和 BA 仅使用明确方向。空值与弃权不填补。"
        "表中并列列出有数值和有方向的样本数，二者均以同一行的保留样本为范围。",
        _table(["输入", "层次", "覆盖 n/N", "有数值 / 有方向（份）", *METRICS], language),
        "整卡换只替换证据，核对的结局仍属于原样本。下表用真实卡减去整卡换。各自可评按上表各臂实际分母计算，"
        "共同可评仅保留两臂都有数值和方向且符合相应保留条件的同一批样本。",
        _table(["层次", "比较范围", *DELTAS], mismatch),
    ]
    return "\n\n".join(sections)+"\n"
