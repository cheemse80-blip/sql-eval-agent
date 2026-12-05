"""
命令行交互式自然语言查数工具
示例：
  python scripts/ask.py "统计 2025 年各商品品类的毛利额和毛利率"
  python scripts/ask.py "统计 2025 年全年的 GMV 和净营收" --mode baseline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from src.sql_agent import TextToSQLAgent, load_dotenv_file


def main() -> None:
    load_dotenv_file(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="零售数仓 Text-to-SQL 命令行助手")
    parser.add_argument("question", type=str, help="自然语言业务问题")
    parser.add_argument("--mode", choices=["agent", "baseline"], default="agent", help="运行模式")
    args = parser.parse_args()

    console = Console()
    agent = TextToSQLAgent(
        db_path=ROOT_DIR / "data" / "retail_dw.duckdb",
        semantic_yaml_path=ROOT_DIR / "config" / "semantic_layer.yaml",
    )

    console.print(f"[bold cyan]模式:[/bold cyan] {args.mode} | [bold cyan]模型:[/bold cyan] {agent.model}")
    res = agent.run(args.question, mode=args.mode)

    console.print(Panel(Syntax(res.sql or "-- EMPTY --", "sql", theme="monokai", word_wrap=True), title="生成的 DuckDB SQL"))
    if not res.success:
        console.print(f"[bold red]执行失败 (尝试 {res.attempts} 次):[/bold red] {res.error}")
        return

    df = res.df
    table = Table(title=f"查询结果 (共 {len(df)} 行 | 耗时 {res.latency_sec}s | Tokens: {res.prompt_tokens}+{res.completion_tokens})")
    for col in df.columns:
        table.add_column(str(col))
    for _, row in df.head(20).iterrows():
        table.add_row(*[str(v) for v in row.tolist()])
    console.print(table)


if __name__ == "__main__":
    main()
