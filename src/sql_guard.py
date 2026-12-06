"""
基于 sqlglot 的 SQL AST 安全护栏与表级血缘解析器 (SQL AST Guardrail & Lineage)
支持 DuckDB 与 SQLite (BIRD-SQL) 双语法方言：
1. AST 级只读校验（禁止多语句、禁止所有 DDL/DML/管理命令，防正则绕过与误杀）
2. 执行前静态表名幻觉检测（剔除 CTE 别名后与真实表清单比对）
3. 自动安全 LIMIT 注入（防止明细查询打爆内存）
4. 表级/字段级血缘与查询复杂度特征提取（JOIN / 聚合 / 窗口函数）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import sqlglot
from sqlglot import exp


ALLOWED_ROOT_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except)

FORBIDDEN_NODE_TYPES = tuple(
    t
    for t in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Create", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Command", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Merge", None),
    )
    if t is not None
)


@dataclass
class SQLGuardResult:
    ok: bool
    safe_sql: str
    error: str = ""
    error_code: str = ""
    tables_used: list[str] = field(default_factory=list)
    cte_names: list[str] = field(default_factory=list)
    columns_used: list[str] = field(default_factory=list)
    has_join: bool = False
    has_aggregation: bool = False
    has_window: bool = False
    limit_injected: bool = False


def inspect_and_guard_sql(
    sql: str,
    dialect: str = "duckdb",
    valid_tables: Iterable[str] | None = None,
    auto_limit: int = 0,
) -> SQLGuardResult:
    """
    通过 sqlglot 解析 SQL AST，完成安全校验、表幻觉检测、血缘提取与可选 LIMIT 注入。
    """
    raw = (sql or "").strip().rstrip(";").strip()
    if not raw:
        return SQLGuardResult(ok=False, safe_sql="", error="Empty SQL generated.", error_code="EMPTY_SQL")

    try:
        parsed_list = sqlglot.parse(raw, read=dialect)
    except Exception as exc:
        return SQLGuardResult(
            ok=False,
            safe_sql=raw,
            error=f"SQL AST parse error: {exc}",
            error_code="PARSE_ERROR",
        )

    parsed_list = [node for node in parsed_list if node is not None]
    if len(parsed_list) != 1:
        return SQLGuardResult(
            ok=False,
            safe_sql=raw,
            error=f"Only single-statement queries are allowed, got {len(parsed_list)} statements.",
            error_code="MULTI_STATEMENT",
        )

    ast = parsed_list[0]

    # 1. 根节点必须是只读查询类型
    if not isinstance(ast, ALLOWED_ROOT_TYPES):
        return SQLGuardResult(
            ok=False,
            safe_sql=raw,
            error=f"Only read-only SELECT queries are allowed; got root node '{type(ast).__name__}'.",
            error_code="FORBIDDEN_OPERATION",
        )

    # 2. 递归检查整棵 AST 是否暗藏任何写操作/管理节点
    for bad_type in FORBIDDEN_NODE_TYPES:
        found = ast.find(bad_type)
        if found is not None:
            return SQLGuardResult(
                ok=False,
                safe_sql=raw,
                error=f"Forbidden SQL operation detected in AST: {bad_type.__name__}",
                error_code="FORBIDDEN_OPERATION",
            )

    # 3. 提取 CTE 名称与真实引用表名（表级血缘）
    cte_names = sorted({cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE) if cte.alias_or_name})
    cte_set = set(cte_names)

    tables_used_raw = []
    for tbl in ast.find_all(exp.Table):
        tname = (tbl.name or "").strip()
        if tname and tname.lower() not in cte_set:
            tables_used_raw.append(tname)
    tables_used = sorted(set(tables_used_raw), key=str.lower)

    # 4. 执行前静态表名幻觉拦截
    if valid_tables is not None:
        valid_lower = {t.lower() for t in valid_tables}
        unknown = [t for t in tables_used if t.lower() not in valid_lower]
        if unknown:
            return SQLGuardResult(
                ok=False,
                safe_sql=raw,
                error=f"Schema hallucination detected before execution: unknown table(s) {unknown}",
                error_code="UNKNOWN_TABLE",
                tables_used=tables_used,
                cte_names=cte_names,
            )

    # 5. 字段血缘与复杂度特征
    columns_used = sorted({c.sql(dialect=dialect) for c in ast.find_all(exp.Column)})
    has_join = ast.find(exp.Join) is not None
    has_agg = ast.find(exp.AggFunc) is not None
    has_window = ast.find(exp.Window) is not None

    # 6. 可选安全 LIMIT 注入（仅对顶层 Select 且无 LIMIT 且非全局无 GROUP BY 聚合时注入）
    limit_injected = False
    safe_sql = raw
    if auto_limit > 0 and isinstance(ast, exp.Select):
        has_group = ast.args.get("group") is not None
        has_limit = ast.args.get("limit") is not None
        if not has_limit and (not has_agg or has_group):
            ast_with_limit = ast.limit(auto_limit)
            safe_sql = ast_with_limit.sql(dialect=dialect)
            limit_injected = True

    return SQLGuardResult(
        ok=True,
        safe_sql=safe_sql,
        tables_used=tables_used,
        cte_names=cte_names,
        columns_used=columns_used,
        has_join=has_join,
        has_aggregation=has_agg,
        has_window=has_window,
        limit_injected=limit_injected,
    )
