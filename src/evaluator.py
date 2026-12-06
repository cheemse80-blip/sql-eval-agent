"""
下游执行级评测器与统计学检验引擎 (Evaluator & Statistical Engine)
核心能力：
1. 执行结果集等价比对（忽略列别名差异，兼容浮点精度与 NaN）
2. Badcase 自动错误归因分类（6 类错误标签）
3. 统计学严谨评估：
   - Bootstrap 95% 置信区间
   - McNemar 精确配对检验 (p-value)
   - 分难度/分类别统计拆解与成本延迟分析
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def _normalize_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)):
            return None
        return float(val)
    if isinstance(val, (int, np.integer)):
        return float(val)
    if pd.isna(val):
        return None
    return str(val).strip()


def _cells_equal(a: Any, b: Any, abs_tol: float = 0.02, rel_tol: float = 1e-3) -> bool:
    na, nb = _normalize_cell(a), _normalize_cell(b)
    if na is None and nb is None:
        return True
    if na is None or nb is None:
        return False
    if isinstance(na, float) and isinstance(nb, float):
        return math.isclose(na, nb, rel_tol=rel_tol, abs_tol=abs_tol)
    return na == nb


def _columns_equal(col_a: pd.Series, col_b: pd.Series) -> bool:
    for a, b in zip(col_a.tolist(), col_b.tolist()):
        if not _cells_equal(a, b):
            return False
    return True


def compare_dataframes(gold_df: pd.DataFrame, pred_df: pd.DataFrame | None) -> tuple[bool, str]:
    """
    比对标准答案 DataFrame 与预测 DataFrame 是否结果等价。
    1. 忽略列别名差异；
    2. 兼容浮点容差与 NaN/None；
    3. 兼容列顺序置换（只要每列值集合一一对应即可通过，避免因 SELECT 列顺序不同误杀）。
    """
    if pred_df is None:
        return False, "no_dataframe"
    if len(pred_df) == 0 and len(gold_df) > 0:
        return False, "empty_result"
    if pred_df.shape != gold_df.shape:
        return False, f"shape_mismatch: expected {gold_df.shape}, got {pred_df.shape}"

    n_rows, n_cols = gold_df.shape
    # 先尝试按列位置直接比对
    mismatches = []
    for r in range(n_rows):
        for c in range(n_cols):
            gv = gold_df.iloc[r, c]
            pv = pred_df.iloc[r, c]
            if not _cells_equal(gv, pv):
                mismatches.append((r, c, gv, pv))
                if len(mismatches) >= 3:
                    break
        if len(mismatches) >= 3:
            break

    if not mismatches:
        return True, "exact_match"

    # 若多列位置可能互换，尝试列顺序无关的一一贪心匹配
    if n_cols >= 2:
        used_pred_cols: set[int] = set()
        all_matched = True
        for gc in range(n_cols):
            found = False
            for pc in range(n_cols):
                if pc in used_pred_cols:
                    continue
                if _columns_equal(gold_df.iloc[:, gc], pred_df.iloc[:, pc]):
                    used_pred_cols.add(pc)
                    found = True
                    break
            if not found:
                all_matched = False
                break
        if all_matched:
            return True, "col_order_invariant_match"

    sample = "; ".join(f"row{r}[col{c}]: gold={gv} vs pred={pv}" for r, c, gv, pv in mismatches)
    return False, f"value_mismatch: {sample}"


def classify_error(exec_ok: bool, exec_error: str, match_ok: bool, match_detail: str) -> str:
    """将失败样本自动归因到明确的错误类别。"""
    if match_ok:
        return "passed"
    if not exec_ok:
        err_lower = (exec_error or "").lower()
        if "unsafe_sql" in err_lower:
            return "unsafe_sql"
        if any(k in err_lower for k in ["binder error", "does not exist", "not found", "referenced column", "catalog error"]):
            return "schema_hallucination"
        return "syntax_or_runtime_error"

    if match_detail == "empty_result":
        return "empty_result"
    if match_detail.startswith("shape_mismatch"):
        return "row_or_col_mismatch"
    if match_detail.startswith("value_mismatch"):
        return "metric_definition_error"
    return "other_error"


def bootstrap_ci(
    values: list[int | float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, float]:
    """计算均值的非参数 Bootstrap 置信区间。"""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_val = float(arr.mean())
    if len(arr) == 1:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4)}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    low = float(np.percentile(boot_means, 100 * (alpha / 2)))
    high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
    }


def mcnemar_exact_test(baseline_pass: list[int], agent_pass: list[int]) -> dict[str, Any]:
    """
    配对二分类 A/B 检验（McNemar 精确二项检验）：
    - both_pass: 两者皆对
    - both_fail: 两者皆错
    - improved (b): Baseline 错 -> Agent 对
    - regressed (c): Baseline 对 -> Agent 错
    """
    assert len(baseline_pass) == len(agent_pass)
    both_pass = sum(1 for b, a in zip(baseline_pass, agent_pass) if b == 1 and a == 1)
    both_fail = sum(1 for b, a in zip(baseline_pass, agent_pass) if b == 0 and a == 0)
    improved = sum(1 for b, a in zip(baseline_pass, agent_pass) if b == 0 and a == 1)
    regressed = sum(1 for b, a in zip(baseline_pass, agent_pass) if b == 1 and a == 0)

    n_discordant = improved + regressed
    if n_discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(improved, n=n_discordant, p=0.5, alternative="two-sided").pvalue)

    if p_value < 0.01:
        verdict = "高度统计显著 (p < 0.01)"
    elif p_value < 0.05:
        verdict = "统计显著 (p < 0.05)"
    elif p_value < 0.10:
        verdict = "边缘显著 (0.05 <= p < 0.10)"
    else:
        verdict = "无统计显著差异 (p >= 0.10)"

    return {
        "both_pass": both_pass,
        "both_fail": both_fail,
        "improved": improved,
        "regressed": regressed,
        "n_discordant": n_discordant,
        "p_value": round(p_value, 5),
        "significant_005": p_value < 0.05,
        "verdict": verdict,
    }


def estimate_cost_cny(
    prompt_tokens: int,
    completion_tokens: int,
    input_price_per_m: float = 2.0,
    output_price_per_m: float = 8.0,
) -> float:
    """按 DeepSeek API 参考单价估算成本（人民币元）。"""
    cost = (prompt_tokens / 1_000_000) * input_price_per_m + (completion_tokens / 1_000_000) * output_price_per_m
    return round(cost, 4)


def summarize_experiment(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总整场 A/B 评测的总体统计、分类别拆解与错误归因。"""
    n = len(records)
    b_pass = [int(r["baseline"]["match_ok"]) for r in records]
    a_pass = [int(r["agent"]["match_ok"]) for r in records]
    b_valid = [int(r["baseline"]["exec_ok"]) for r in records]
    a_valid = [int(r["agent"]["exec_ok"]) for r in records]

    def _agg_mode(mode: str, pass_list: list[int], valid_list: list[int]) -> dict[str, Any]:
        p_tok = sum(r[mode]["prompt_tokens"] for r in records)
        c_tok = sum(r[mode]["completion_tokens"] for r in records)
        avg_lat = round(float(np.mean([r[mode]["latency_sec"] for r in records])), 3) if n else 0.0
        avg_att = round(float(np.mean([r[mode]["attempts"] for r in records])), 2) if n else 0.0
        err_dist: dict[str, int] = {}
        for r in records:
            ec = r[mode]["error_type"]
            err_dist[ec] = err_dist.get(ec, 0) + 1
        return {
            "pass_count": sum(pass_list),
            "total": n,
            "accuracy": bootstrap_ci(pass_list),
            "valid_sql_rate": bootstrap_ci(valid_list),
            "avg_latency_sec": avg_lat,
            "avg_attempts": avg_att,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "estimated_cost_cny": estimate_cost_cny(p_tok, c_tok),
            "error_distribution": err_dist,
        }

    # 按题目类别拆解
    categories = sorted({r["category"] for r in records})
    by_category: dict[str, Any] = {}
    for cat in categories:
        sub = [r for r in records if r["category"] == cat]
        sb = [int(r["baseline"]["match_ok"]) for r in sub]
        sa = [int(r["agent"]["match_ok"]) for r in sub]
        by_category[cat] = {
            "count": len(sub),
            "baseline_acc": round(float(np.mean(sb)), 4),
            "agent_acc": round(float(np.mean(sa)), 4),
            "delta": round(float(np.mean(sa) - np.mean(sb)), 4),
        }

    mcnemar = mcnemar_exact_test(b_pass, a_pass)
    delta_acc = round((sum(a_pass) - sum(b_pass)) / n, 4) if n else 0.0

    return {
        "n_cases": n,
        "baseline": _agg_mode("baseline", b_pass, b_valid),
        "agent": _agg_mode("agent", a_pass, a_valid),
        "delta_accuracy": delta_acc,
        "mcnemar": mcnemar,
        "by_category": by_category,
    }
