"""
一键运行 A/B 统计学评测（Baseline vs Agent）并生成交互式 HTML 报告
用法：
  1. 真实调用 DeepSeek API 跑全量 24 题：
     python scripts/run_eval.py
  2. 先跑前 5 题快速测试：
     python scripts/run_eval.py --limit 5
  3. 离线模拟测试（不消耗 API，验证评测与报告全链路）：
     python scripts/run_eval.py --mock
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import duckdb

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.table import Table

from src.evaluator import classify_error, compare_dataframes, summarize_experiment
from src.report import generate_html_report
from src.sql_agent import AgentResult, TextToSQLAgent, load_dotenv_file


def _mock_agent_run(db_path: Path, case: dict[str, Any], mode: str) -> AgentResult:
    """离线模拟模式：构造典型 Baseline 错误与 Agent 修复结果，用于端到端链路自测。"""
    con = duckdb.connect(str(db_path), read_only=True)
    gold_sql = case["gold_sql"]
    cat = case["category"]
    qid = case["id"]

    if mode == "baseline":
        # 模拟 Baseline 在 metric_trap / window_advanced 中常见口径遗漏（如漏剔除测试账号或误用字段）
        if cat == "metric_trap":
            bad_sql = gold_sql.replace("COALESCE(m.is_test_account, FALSE) = FALSE", "1=1").replace("m.is_test_account = FALSE", "1=1")
            if qid == "Q13":
                bad_sql = "SELECT ROUND(SUM(gross_amount), 2) AS gmv, ROUND(SUM(paid_amount), 2) AS net_revenue FROM fact_orders"
            df = con.execute(bad_sql).df()
            con.close()
            return AgentResult(mode=mode, question=case["question"], sql=bad_sql, success=True, df=df, attempts=1, prompt_tokens=320, completion_tokens=65, latency_sec=1.1)
        if qid in ("Q19", "Q23"):
            bad_sql = "SELECT wrong_col FROM fact_orders"
            con.close()
            return AgentResult(mode=mode, question=case["question"], sql=bad_sql, success=False, df=None, error='Binder Error: Referenced column "wrong_col" not found', attempts=1, prompt_tokens=320, completion_tokens=40, latency_sec=0.9)
        if qid in ("Q04", "Q07"):
            # 模拟漏掉测试账号过滤
            bad_sql = gold_sql.replace("COALESCE(m.is_test_account, FALSE) = FALSE", "1=1")
            df = con.execute(bad_sql).df()
            con.close()
            return AgentResult(mode=mode, question=case["question"], sql=bad_sql, success=True, df=df, attempts=1, prompt_tokens=310, completion_tokens=55, latency_sec=1.0)

    # Agent 模拟：绝大多数通过，保留 1 题模拟仍有提升空间
    if mode == "agent" and qid == "Q24":
        bad_sql = gold_sql.replace("IN ('黑金', '金卡')", "= '黑金'")
        df = con.execute(bad_sql).df()
        con.close()
        return AgentResult(mode=mode, question=case["question"], sql=bad_sql, success=True, df=df, attempts=2, prompt_tokens=1150, completion_tokens=95, latency_sec=2.1)

    df = con.execute(gold_sql).df()
    con.close()
    return AgentResult(
        mode=mode,
        question=case["question"],
        sql=gold_sql,
        success=True,
        df=df,
        attempts=1 if mode == "baseline" else (2 if qid in ("Q19", "Q23") else 1),
        prompt_tokens=310 if mode == "baseline" else 1100,
        completion_tokens=60 if mode == "baseline" else 85,
        latency_sec=1.0 if mode == "baseline" else 1.6,
    )


def main() -> None:
    load_dotenv_file(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="运行 Text-to-SQL A/B 统计学评测")
    parser.add_argument("--limit", type=int, default=0, help="仅评测前 N 道题（0 表示全部 24 题）")
    parser.add_argument("--mock", action="store_true", help="离线模拟模式（不调用外部 API）")
    args = parser.parse_args()

    console = Console()
    db_path = ROOT_DIR / "data" / "retail_dw.duckdb"
    sem_path = ROOT_DIR / "config" / "semantic_layer.yaml"
    bench_path = ROOT_DIR / "data" / "benchmark.json"
    out_dir = ROOT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(bench_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    if args.limit > 0:
        cases = cases[: args.limit]

    agent = None if args.mock else TextToSQLAgent(db_path=db_path, semantic_yaml_path=sem_path)
    model_name = "mock-offline-simulator" if args.mock else agent.model

    con = duckdb.connect(str(db_path), read_only=True)
    records: list[dict[str, Any]] = []

    console.print(f"[bold cyan]开始评测[/bold cyan] | 模式: {'离线模拟' if args.mock else 'DeepSeek API 实测'} | 模型: {model_name} | 题数: {len(cases)}\n")

    for idx, case in enumerate(cases, 1):
        gold_df = con.execute(case["gold_sql"]).df()
        b_res = _mock_agent_run(db_path, case, "baseline") if args.mock else agent.run(case["question"], mode="baseline")
        a_res = _mock_agent_run(db_path, case, "agent") if args.mock else agent.run(case["question"], mode="agent")

        b_match, b_detail = compare_dataframes(gold_df, b_res.df) if b_res.success else (False, "exec_failed")
        a_match, a_detail = compare_dataframes(gold_df, a_res.df) if a_res.success else (False, "exec_failed")

        b_err_type = classify_error(b_res.success, b_res.error, b_match, b_detail)
        a_err_type = classify_error(a_res.success, a_res.error, a_match, a_detail)

        records.append({
            "id": case["id"],
            "category": case["category"],
            "difficulty": case["difficulty"],
            "question": case["question"],
            "gold_sql": case["gold_sql"],
            "baseline": {
                "sql": b_res.sql,
                "exec_ok": b_res.success,
                "error": b_res.error,
                "match_ok": b_match,
                "match_detail": b_detail,
                "error_type": b_err_type,
                "attempts": b_res.attempts,
                "prompt_tokens": b_res.prompt_tokens,
                "completion_tokens": b_res.completion_tokens,
                "latency_sec": b_res.latency_sec,
            },
            "agent": {
                "sql": a_res.sql,
                "exec_ok": a_res.success,
                "error": a_res.error,
                "match_ok": a_match,
                "match_detail": a_detail,
                "error_type": a_err_type,
                "attempts": a_res.attempts,
                "prompt_tokens": a_res.prompt_tokens,
                "completion_tokens": a_res.completion_tokens,
                "latency_sec": a_res.latency_sec,
            },
        })

        console.print(
            f"[{idx:02d}/{len(cases):02d}] {case['id']} ({case['category']:<15}) | "
            f"Baseline: {'[green]PASS[/green]' if b_match else f'[red]FAIL[/red]({b_err_type})'} | "
            f"Agent: {'[green]PASS[/green]' if a_match else f'[red]FAIL[/red]({a_err_type})'}"
        )

    con.close()
    summary = summarize_experiment(records)

    json_path = out_dir / ("eval_results_mock.json" if args.mock else "eval_results.json")
    html_path = out_dir / ("eval_report_mock.html" if args.mock else "eval_report.html")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"model": model_name, "summary": summary, "records": records}, f, ensure_ascii=False, indent=2)

    generate_html_report(summary, records, html_path, model_name=model_name)

    # 终端汇总表
    tbl = Table(title="\nA/B 统计学评测汇总")
    tbl.add_column("指标")
    tbl.add_column("Baseline (仅 DDL)")
    tbl.add_column("Agent (语义层 + 自愈)")
    b = summary["baseline"]
    a = summary["agent"]
    tbl.add_row("执行准确率", f"{b['accuracy']['mean']*100:.1f}%", f"{a['accuracy']['mean']*100:.1f}%")
    tbl.add_row("95% Bootstrap CI", f"[{b['accuracy']['ci_low']*100:.1f}%, {b['accuracy']['ci_high']*100:.1f}%]", f"[{a['accuracy']['ci_low']*100:.1f}%, {a['accuracy']['ci_high']*100:.1f}%]")
    tbl.add_row("SQL 可执行率", f"{b['valid_sql_rate']['mean']*100:.1f}%", f"{a['valid_sql_rate']['mean']*100:.1f}%")
    tbl.add_row("平均耗时 (s)", str(b["avg_latency_sec"]), str(a["avg_latency_sec"]))
    tbl.add_row("估算成本 (CNY)", f"¥{b['estimated_cost_cny']:.4f}", f"¥{a['estimated_cost_cny']:.4f}")
    console.print(tbl)

    mc = summary["mcnemar"]
    console.print(
        f"\n[bold]McNemar 配对检验:[/bold] 逆转 +{mc['improved']} / 退步 -{mc['regressed']} | "
        f"p-value = [bold cyan]{mc['p_value']}[/bold cyan] ({mc['verdict']})"
    )
    console.print(f"[bold green]HTML 交互报告已生成:[/bold green] {html_path}")


if __name__ == "__main__":
    main()
