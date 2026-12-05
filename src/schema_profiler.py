"""
上游数据探查器 (Schema Profiler & Context Builder)
功能：
1. 自动扫描 DuckDB 表结构、行数、空值率、低基数枚举值（数据质量体检）
2. 生成两种上下文：
   - raw_ddl: 仅原始表结构（供 Baseline 对照组使用）
   - enriched_context: 表结构 + 数据分布画像 + 业务语义层（供 Agent 增强组使用）
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import duckdb
import yaml


def profile_database(db_path: str | Path) -> dict[str, Any]:
    """自动探查 DuckDB 中所有表的 Schema、行数、空值率及枚举样例。"""
    con = duckdb.connect(str(db_path), read_only=True)
    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    profile: dict[str, Any] = {}

    for tbl in tables:
        row_count = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        desc = con.execute(f"DESCRIBE {tbl}").fetchall()
        cols = []
        for col_name, col_type, *_ in desc:
            null_cnt = con.execute(
                f"SELECT COUNT(*) FROM {tbl} WHERE {col_name} IS NULL"
            ).fetchone()[0]
            null_rate = round(null_cnt / row_count, 4) if row_count > 0 else 0.0
            distinct_cnt = con.execute(
                f"SELECT COUNT(DISTINCT {col_name}) FROM {tbl}"
            ).fetchone()[0]

            sample_values: list[Any] = []
            if 0 < distinct_cnt <= 12:
                vals = con.execute(
                    f"SELECT DISTINCT {col_name} FROM {tbl} WHERE {col_name} IS NOT NULL ORDER BY 1 LIMIT 12"
                ).fetchall()
                sample_values = [v[0] for v in vals]

            cols.append({
                "name": col_name,
                "type": col_type,
                "null_rate": null_rate,
                "distinct_count": distinct_cnt,
                "enum_values": sample_values,
            })

        profile[tbl] = {
            "row_count": row_count,
            "columns": cols,
        }

    con.close()
    return profile


def build_raw_ddl_context(db_path: str | Path) -> str:
    """仅返回原始 DDL 风格表结构（Baseline 对照组使用，不含业务口径与数据画像）。"""
    profile = profile_database(db_path)
    lines = ["以下是 DuckDB 数据库中的表结构："]
    for tbl, info in profile.items():
        col_defs = ", ".join(f"{c['name']} {c['type']}" for c in info["columns"])
        lines.append(f"- {tbl} ({col_defs})")
    return "\n".join(lines)


def build_semantic_context(db_path: str | Path, semantic_yaml_path: str | Path) -> str:
    """融合自动 Schema 画像 + 业务语义层 YAML（Agent 增强组使用）。"""
    profile = profile_database(db_path)
    with open(semantic_yaml_path, "r", encoding="utf-8") as f:
        semantic = yaml.safe_load(f)

    sections: list[str] = []

    sections.append("## 一、全局业务口径与防坑规则（必须严格遵守）")
    for idx, rule in enumerate(semantic.get("global_rules", []), 1):
        sections.append(f"{idx}. {rule}")

    sections.append("\n## 二、核心指标官方定义")
    for metric_name, m in semantic.get("metrics", {}).items():
        aliases = "、".join(m.get("aliases", []))
        line = f"- **{metric_name}**"
        if aliases:
            line += f"（别名：{aliases}）"
        line += f"：{m.get('definition', '')}"
        if m.get("sql_expression"):
            line += f" | 参考表达式：`{m['sql_expression']}`"
        sections.append(line)

    sections.append("\n## 三、表结构、数据分布与字段说明")
    sem_tables = semantic.get("tables", {})
    for tbl, info in profile.items():
        t_meta = sem_tables.get(tbl, {})
        sections.append(f"\n### 表 `{tbl}`（共 {info['row_count']:,} 行）")
        if t_meta.get("description"):
            sections.append(f"- 说明：{t_meta['description']}")
        if t_meta.get("foreign_keys"):
            sections.append(f"- 关联关系：{'; '.join(t_meta['foreign_keys'])}")

        col_desc_map = t_meta.get("columns", {})
        for c in info["columns"]:
            cname = c["name"]
            desc = col_desc_map.get(cname, "")
            extras = []
            if c["null_rate"] > 0:
                extras.append(f"空值率={c['null_rate']*100:.1f}%")
            if c["enum_values"]:
                extras.append(f"枚举值={c['enum_values']}")
            extra_str = f" [{'；'.join(extras)}]" if extras else ""
            sections.append(f"  - `{cname}` ({c['type']}): {desc}{extra_str}")

    return "\n".join(sections)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    db = root / "data" / "retail_dw.duckdb"
    sem = root / "config" / "semantic_layer.yaml"
    print("=== SEMANTIC CONTEXT PREVIEW ===")
    print(build_semantic_context(db, sem)[:1800])
