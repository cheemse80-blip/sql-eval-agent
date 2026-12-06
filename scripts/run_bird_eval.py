"""
BIRD-SQL (Mini-Dev) 单库 / 跨多库真实基准评测脚本
支持对比：
  - Baseline: 全量原始 DDL（无 Schema Linking、无 Evidence、无自愈）
  - Agent Linked: 动态 Schema Linking (Top-K + 外键图 BFS + 高基数样例值) + Evidence + sqlglot AST 护栏 + 空结果/报错自愈

用法示例：
  1. 单库评测：
     python scripts/run_bird_eval.py --db formula_1 --limit 15
  2. 跨 4 大多表业务域联合评测（合计 39 张表，每库 15 题 = 60 题）：
     python scripts/run_bird_eval.py --dbs formula_1,superhero,financial,codebase_community --per-db 15
  3. 全 11 库（75 张表）仅测 Schema Linking 召回率与上下文压缩率（零 API 消耗）：
     python scripts/run_bird_eval.py --dbs all --per-db 0 --linking-only
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.table import Table

from src.evaluator import classify_error, compare_dataframes, summarize_experiment
from src.report import generate_html_report
from src.schema_linker import DynamicSchemaLinker
from src.sql_agent import TextToSQLAgent, load_dotenv_file
from src.sql_guard import inspect_and_guard_sql


def find_bird_files(bird_dir: Path) -> tuple[Path, Path]:
    """自动定位 BIRD Mini-Dev 的题目 JSON 和 dev_databases 目录。"""
    json_candidates = list(bird_dir.rglob("mini_dev_sqlite.json")) + list(bird_dir.rglob("dev.json"))
    db_candidates = [p for p in bird_dir.rglob("dev_databases") if p.is_dir()]
    if not json_candidates or not db_candidates:
        raise FileNotFoundError(
            f"未在 {bird_dir} 中找到 BIRD-SQL 文件（需要 mini_dev_sqlite.json 和 dev_databases/ 目录）。\n"
            "请先运行：python scripts/setup_bird.py"
        )
    return json_candidates[0], db_candidates[0]


def evaluate_linking_recall(
    db_path: Path,
    cases: list[dict[str, Any]],
    top_k: int = 4,
) -> dict[str, Any]:
    """零 API 消耗：离线评估 DynamicSchemaLinker 在多表 BIRD 数据库上的表召回率与 Token 节省。"""
    linker = DynamicSchemaLinker(db_path=db_path, dialect="sqlite")
    valid_tables = list(linker.tables.keys())
    full_hits = 0
    total_gold_tables = 0
    recalled_gold_tables = 0
    reductions = []

    for c in cases:
        gold_guard = inspect_and_guard_sql(c["SQL"], dialect="sqlite", valid_tables=valid_tables)
        gold_tbls = {t.lower() for t in gold_guard.tables_used}
        if not gold_tbls:
            continue
        link_res = linker.link_schema(c["question"], evidence=c.get("evidence", ""), top_k=top_k)
        sel_tbls = {t.lower() for t in link_res.selected_tables}
        hit_cnt = len(gold_tbls & sel_tbls)
        total_gold_tables += len(gold_tbls)
        recalled_gold_tables += hit_cnt
        if gold_tbls.issubset(sel_tbls):
            full_hits += 1
        reductions.append(link_res.token_reduction_pct)

    n = len(reductions)
    return {
        "total_tables_in_db": len(valid_tables),
        "evaluated_questions": n,
        "exact_table_set_recall": round(full_hits / max(n, 1), 4),
        "table_level_recall": round(recalled_gold_tables / max(total_gold_tables, 1), 4),
        "avg_context_reduction_pct": round(sum(reductions) / max(n, 1), 1),
    }


def main() -> None:
    load_dotenv_file(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="BIRD-SQL 单库/跨库 Schema Linking 与 A/B 统计学评测")
    parser.add_argument("--bird-dir", type=str, default=str(ROOT_DIR / "data" / "bird"), help="BIRD Mini-Dev 解压目录")
    parser.add_argument("--db", type=str, default="", help="单个数据库名（如 formula_1）")
    parser.add_argument("--dbs", type=str, default="", help="多个数据库名逗号分隔，或填 'all' 表示全部 11 库")
    parser.add_argument("--limit", type=int, default=15, help="单库模式下的题目数量上限（0 表示全量）")
    parser.add_argument("--per-db", type=int, default=10, help="多库模式下每个库抽取的题目数（0 表示全量）")
    parser.add_argument("--top-k", type=int, default=4, help="Schema Linking 种子表召回数")
    parser.add_argument("--linking-only", action="store_true", help="仅评估 Schema Linking 表召回率与上下文压缩率（不调用 LLM API）")
    args = parser.parse_args()

    console = Console()
    json_path, db_root = find_bird_files(Path(args.bird_dir))
    with open(json_path, "r", encoding="utf-8") as f:
        all_cases = json.load(f)

    available_dbs = sorted({c.get("db_id", "") for c in all_cases if c.get("db_id")})
    if args.dbs:
        target_dbs = available_dbs if args.dbs.strip().lower() == "all" else [d.strip() for d in args.dbs.split(",") if d.strip()]
        per_db_limit = args.per_db
    else:
        single_db = args.db or "formula_1"
        target_dbs = [single_db]
        per_db_limit = args.limit

    for d in target_dbs:
        if d not in available_dbs:
            raise ValueError(f"数据库 '{d}' 不存在。可用数据库：{available_dbs}")

    # 1. 跨库 Schema Linking 体检汇总
    link_table = Table(title=f"BIRD-SQL 跨库 Schema Linking 体检（共 {len(target_dbs)} 个库）")
    link_table.add_column("数据库")
    link_table.add_column("表数量", justify="right")
    link_table.add_column("题数", justify="right")
    link_table.add_column("表级召回率", justify="right")
    link_table.add_column("整题完全召回", justify="right")
    link_table.add_column("上下文压缩率", justify="right")

    db_cases_map: dict[str, list[dict[str, Any]]] = {}
    all_link_stats: dict[str, Any] = {}
    total_tables_across = 0

    for db_name in target_dbs:
        db_cases = [c for c in all_cases if c.get("db_id") == db_name]
        if per_db_limit > 0:
            db_cases = db_cases[:per_db_limit]
        db_cases_map[db_name] = db_cases

        db_path = db_root / db_name / f"{db_name}.sqlite"
        st = evaluate_linking_recall(db_path, db_cases, top_k=args.top_k)
        all_link_stats[db_name] = st
        total_tables_across += st["total_tables_in_db"]
        link_table.add_row(
            db_name,
            str(st["total_tables_in_db"]),
            str(st["evaluated_questions"]),
            f"{st['table_level_recall']*100:.1f}%",
            f"{st['exact_table_set_recall']*100:.1f}%",
            f"-{st['avg_context_reduction_pct']:.1f}%",
        )

    console.print(link_table)
    console.print(f"覆盖总表数: [bold cyan]{total_tables_across}[/bold cyan] 张表 | 总题数: [bold cyan]{sum(len(v) for v in db_cases_map.values())}[/bold cyan]\n")
    if args.linking_only:
        return

    # 2. 跨库真实 A/B 评测
    records: list[dict[str, Any]] = []
    model_name = ""
    total_q = sum(len(v) for v in db_cases_map.values())
    done_q = 0

    for db_name in target_dbs:
        db_path = db_root / db_name / f"{db_name}.sqlite"
        agent = TextToSQLAgent(db_path=db_path, dialect="sqlite")
        model_name = agent.model
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

        for c in db_cases_map[db_name]:
            done_q += 1
            qid = f"{db_name}_{c.get('question_id', done_q)}"
            q_text = c["question"]
            evidence = c.get("evidence", "")
            gold_sql = c["SQL"]
            diff = c.get("difficulty", "moderate")

            try:
                gold_df = pd.read_sql_query(gold_sql, con)
            except Exception as exc:
                console.print(f"[yellow]跳过 {qid}（Gold SQL 执行异常: {exc}）[/yellow]")
                continue

            b_res = agent.run(q_text, mode="baseline")
            a_res = agent.run(q_text, mode="agent_linked", evidence=evidence, top_k_tables=args.top_k)

            b_match, b_detail = compare_dataframes(gold_df, b_res.df) if b_res.success else (False, "exec_failed")
            a_match, a_detail = compare_dataframes(gold_df, a_res.df) if a_res.success else (False, "exec_failed")

            b_err = classify_error(b_res.success, b_res.error, b_match, b_detail)
            a_err = classify_error(a_res.success, a_res.error, a_match, a_detail)

            records.append({
                "id": qid,
                "db_id": db_name,
                # 多库模式下按数据库分组展示，单库模式下按难度展示
                "category": db_name if len(target_dbs) > 1 else diff,
                "difficulty": diff,
                "question": f"[{db_name}] {q_text}" if len(target_dbs) > 1 else q_text,
                "gold_sql": gold_sql,
                "baseline": {
                    "sql": b_res.sql,
                    "exec_ok": b_res.success,
                    "error": b_res.error,
                    "match_ok": b_match,
                    "match_detail": b_detail,
                    "error_type": b_err,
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
                    "error_type": a_err,
                    "attempts": a_res.attempts,
                    "prompt_tokens": a_res.prompt_tokens,
                    "completion_tokens": a_res.completion_tokens,
                    "latency_sec": a_res.latency_sec,
                    "linked_tables": a_res.linked_tables,
                    "bridge_tables": a_res.bridge_tables,
                    "token_reduction_pct": a_res.token_reduction_pct,
                },
            })

            console.print(
                f"[{done_q:02d}/{total_q:02d}] {qid:<28} | "
                f"Linked {len(a_res.linked_tables)}/{len(agent.valid_tables)} (-{a_res.token_reduction_pct:.0f}%) | "
                f"Base: {'[green]PASS[/green]' if b_match else f'[red]FAIL[/red]({b_err})'} | "
                f"Agent: {'[green]PASS[/green]' if a_match else f'[red]FAIL[/red]({a_err})'}"
            )

        con.close()

    summary = summarize_experiment(records)
    summary["bird_linking_stats"] = all_link_stats

    tag = target_dbs[0] if len(target_dbs) == 1 else f"multi_{len(target_dbs)}dbs"
    out_dir = ROOT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / f"bird_{tag}_results.json"
    html_out = out_dir / f"bird_{tag}_report.html"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"dbs": target_dbs, "model": model_name, "summary": summary, "records": records}, f, ensure_ascii=False, indent=2)
    generate_html_report(summary, records, html_out, model_name=f"{model_name} | BIRD ({tag})")

    # 终端汇总表
    tbl = Table(title=f"\nBIRD-SQL ({tag}, {total_tables_across} 张表) A/B 统计学评测总榜")
    tbl.add_column("指标")
    tbl.add_column("Baseline (全量 DDL)")
    tbl.add_column("Agent Linked (动态召回+AST+自愈)")
    b, a = summary["baseline"], summary["agent"]
    tbl.add_row("执行准确率", f"{b['accuracy']['mean']*100:.1f}% ({b['pass_count']}/{b['total']})", f"{a['accuracy']['mean']*100:.1f}% ({a['pass_count']}/{a['total']})")
    tbl.add_row("95% Bootstrap CI", f"[{b['accuracy']['ci_low']*100:.1f}%, {b['accuracy']['ci_high']*100:.1f}%]", f"[{a['accuracy']['ci_low']*100:.1f}%, {a['accuracy']['ci_high']*100:.1f}%]")
    tbl.add_row("SQL 可执行率", f"{b['valid_sql_rate']['mean']*100:.1f}%", f"{a['valid_sql_rate']['mean']*100:.1f}%")
    tbl.add_row("平均耗时 (s)", str(b["avg_latency_sec"]), str(a["avg_latency_sec"]))
    tbl.add_row("估算成本 (CNY)", f"¥{b['estimated_cost_cny']:.4f}", f"¥{a['estimated_cost_cny']:.4f}")
    console.print(tbl)

    if len(target_dbs) > 1:
        sub_tbl = Table(title="各业务域数据库准确率拆解")
        sub_tbl.add_column("数据库")
        sub_tbl.add_column("题数", justify="right")
        sub_tbl.add_column("Baseline", justify="right")
        sub_tbl.add_column("Agent Linked", justify="right")
        sub_tbl.add_column("提升 (pp)", justify="right")
        for db_name in target_dbs:
            info = summary["by_category"].get(db_name)
            if info:
                sub_tbl.add_row(
                    db_name,
                    str(info["count"]),
                    f"{info['baseline_acc']*100:.1f}%",
                    f"{info['agent_acc']*100:.1f}%",
                    f"{info['delta']*100:+.1f} pp",
                )
        console.print(sub_tbl)

    mc = summary["mcnemar"]
    console.print(f"\n[bold]McNemar 精确配对检验:[/bold] 逆转 +{mc['improved']} / 退步 -{mc['regressed']} | p = [bold cyan]{mc['p_value']}[/bold cyan] ({mc['verdict']})")
    console.print(f"[bold green]HTML 交互报告已生成:[/bold green] {html_out}")


if __name__ == "__main__":
    main()
