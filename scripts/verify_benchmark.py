"""校验 data/benchmark.json 中所有 Gold SQL 能否在 DuckDB 上正常执行且返回非空结果。"""

from __future__ import annotations

import json
from pathlib import Path
import duckdb


ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "retail_dw.duckdb"
BENCHMARK_PATH = ROOT_DIR / "data" / "benchmark.json"


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    passed = 0
    for case in cases:
        qid = case["id"]
        sql = case["gold_sql"]
        try:
            df = con.execute(sql).df()
            assert len(df) > 0, "Empty result"
            passed += 1
            print(f"[OK] {qid} ({case['category']:<15}) -> {len(df)} rows | sample: {df.iloc[0].to_dict()}")
        except Exception as exc:
            print(f"[FAIL] {qid}: {exc}")

    con.close()
    print(f"\nGold SQL verification: {passed}/{len(cases)} passed.")


if __name__ == "__main__":
    main()
