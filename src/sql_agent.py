"""
Text-to-SQL Data Agent（支持 DuckDB 与 SQLite / BIRD-SQL 双引擎）
内置工业级能力：
  - sqlglot AST 只读安全护栏 + 执行前表名幻觉拦截 + 表级血缘提取
  - 动态多表 Schema Linking + 外键图谱 BFS 自动补全桥接表
  - 报错自愈重试循环 (Self-Correction Loop)
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from openai import OpenAI

from src.schema_linker import DynamicSchemaLinker
from src.schema_profiler import build_raw_ddl_context, build_semantic_context
from src.sql_guard import inspect_and_guard_sql


def load_dotenv_file(env_path: Path) -> None:
    """轻量加载 .env 文件（不强依赖 python-dotenv）。"""
    if not env_path.exists():
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def extract_sql_from_text(text: str) -> str:
    """从大模型回复中提取纯 SQL 语句。"""
    if not text:
        return ""
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    sql = match.group(1).strip() if match else text.strip()
    return sql.rstrip(";").strip()


@dataclass
class AgentResult:
    mode: str
    question: str
    sql: str
    success: bool
    df: pd.DataFrame | None = None
    error: str = ""
    attempts: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0
    tables_used: list[str] = field(default_factory=list)
    linked_tables: list[str] = field(default_factory=list)
    bridge_tables: list[str] = field(default_factory=list)
    token_reduction_pct: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)


class TextToSQLAgent:
    """
    支持多模式对比与双引擎（DuckDB / SQLite）：
    - mode='baseline': 仅原始 DDL，单次生成，不重试
    - mode='agent': 全量语义层/画像 + AST 护栏 + 报错自愈
    - mode='agent_linked': 动态 Schema Linking (Top-K + 外键 BFS) + AST 护栏 + 报错自愈
    """

    def __init__(
        self,
        db_path: str | Path,
        semantic_yaml_path: str | Path | None = None,
        dialect: str = "duckdb",
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.dialect = dialect.lower()
        self.semantic_yaml_path = Path(semantic_yaml_path) if semantic_yaml_path else None
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
        self.model = model or os.getenv("LLM_MODEL", "deepseek-chat")
        self.temperature = temperature

        self.linker = DynamicSchemaLinker(
            db_path=self.db_path,
            dialect=self.dialect,
            semantic_yaml_path=self.semantic_yaml_path,
        )
        self.valid_tables = list(self.linker.tables.keys())

        if self.dialect == "duckdb" and self.semantic_yaml_path and self.semantic_yaml_path.exists():
            self._raw_context = build_raw_ddl_context(self.db_path)
            self._semantic_context = build_semantic_context(self.db_path, self.semantic_yaml_path)
        else:
            self._raw_context = self._build_sqlite_raw_ddl()
            self._semantic_context = self.linker.render_tables_context(sorted(self.valid_tables))

        self._client: OpenAI | None = None

    def _build_sqlite_raw_ddl(self) -> str:
        lines = [f"以下是 {self.dialect.upper()} 数据库中的表结构："]
        for tbl in sorted(self.linker.tables.keys()):
            cols = ", ".join(f"{c['name']} {c['type']}" for c in self.linker.tables[tbl].columns)
            lines.append(f"- {tbl} ({cols})")
        return "\n".join(lines)

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            if not self.api_key or self.api_key == "your_api_key_here":
                raise ValueError(
                    "未检测到有效的 OPENAI_API_KEY！请在项目根目录创建 .env 文件并填入你的 DeepSeek API Key。"
                )
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _build_system_prompt(self, mode: str, context_override: str | None = None, evidence: str = "") -> str:
        dialect_label = "DuckDB SQL" if self.dialect == "duckdb" else "SQLite SQL"
        if mode == "baseline":
            return (
                f"你是一名数据分析师，请根据下方表结构将用户问题转化为可执行的 {dialect_label}。\n"
                "要求：\n"
                "1. 只输出一条 SELECT 或 WITH 查询 SQL，并用 ```sql ... ``` 包裹，不要输出多余解释。\n"
                "2. 确保表名、字段名与下方表结构完全一致。\n\n"
                f"{self._raw_context}"
            )

        ctx = context_override if context_override is not None else self._semantic_context
        if evidence and context_override is None:
            ctx = f"{ctx}\n\n## 领域补充知识 (Evidence)\n- {evidence}"
        return (
            f"你是一名资深数仓工程师与 {dialect_label} 专家，请严格遵循下方的业务口径、领域知识与表结构画像，"
            f"将用户问题转化为精准、高效、只读的 {dialect_label}。\n"
            "输出要求：\n"
            "1. 只输出一条 SELECT 或 WITH 查询 SQL，并用 ```sql ... ``` 包裹，不要输出多余解释。\n"
            "2. 【严格列数】只 SELECT 问题明确要求返回的列！严禁在 SELECT 中附带仅用于 ORDER BY 或过滤的辅助列（例如只问姓名时，不要额外返回出生日期、分数或时间列）。\n"
            "3. 【格式对齐】编写 WHERE / LIKE 条件时，必须严格参照下方字段的「枚举值」或「样例值」格式（例如单圈时间是 '1:54%' 还是 '0:01:54%'），切勿凭空猜测格式。\n"
            "4. 【去重与口径】若问题询问“有哪些/列出名称”且涉及一对多 JOIN，注意使用 DISTINCT 去重；严格落实领域知识 (Evidence) 与指标计算规则；除法使用 NULLIF(..., 0) 防止除零。\n\n"
            f"{ctx}"
        )

    def _execute_sql(self, sql: str, auto_limit: int = 0) -> tuple[bool, pd.DataFrame | None, str, list[str]]:
        guard = inspect_and_guard_sql(
            sql=sql,
            dialect=self.dialect,
            valid_tables=self.valid_tables,
            auto_limit=auto_limit,
        )
        if not guard.ok:
            prefix = "UNSAFE_SQL" if guard.error_code in ("FORBIDDEN_OPERATION", "MULTI_STATEMENT") else guard.error_code
            return False, None, f"{prefix}: {guard.error}", guard.tables_used

        try:
            if self.dialect == "sqlite":
                con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
                df = pd.read_sql_query(guard.safe_sql, con)
                con.close()
            else:
                con = duckdb.connect(str(self.db_path), read_only=True)
                df = con.execute(guard.safe_sql).df()
                con.close()
            return True, df, "", guard.tables_used
        except Exception as exc:
            return False, None, str(exc), guard.tables_used

    def run(
        self,
        question: str,
        mode: str = "agent",
        evidence: str = "",
        max_retries: int = 2,
        top_k_tables: int = 4,
    ) -> AgentResult:
        t0 = time.perf_counter()
        linked_tables: list[str] = []
        bridge_tables: list[str] = []
        token_reduction = 0.0
        context_override: str | None = None

        if mode == "agent_linked":
            req_tables = ["dim_members"] if "dim_members" in self.valid_tables else []
            link_res = self.linker.link_schema(
                question=question,
                evidence=evidence,
                top_k=top_k_tables,
                required_tables=req_tables,
            )
            linked_tables = link_res.selected_tables
            bridge_tables = link_res.bridge_tables
            token_reduction = link_res.token_reduction_pct
            context_override = link_res.linked_context

        system_prompt = self._build_system_prompt(mode, context_override=context_override, evidence=evidence)
        dialect_label = "DuckDB SQL" if self.dialect == "duckdb" else "SQLite SQL"
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"请为以下问题编写 {dialect_label}：\n{question}"},
        ]

        allowed_attempts = 1 if mode == "baseline" else (1 + max_retries)
        total_prompt_tokens = 0
        total_completion_tokens = 0
        history: list[dict[str, Any]] = []
        last_sql = ""
        last_error = ""
        last_tables: list[str] = []

        for attempt in range(1, allowed_attempts + 1):
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            content = resp.choices[0].message.content or ""
            if resp.usage:
                total_prompt_tokens += resp.usage.prompt_tokens or 0
                total_completion_tokens += resp.usage.completion_tokens or 0

            sql = extract_sql_from_text(content)
            last_sql = sql
            ok, df, err, tables_used = self._execute_sql(sql)
            last_tables = tables_used
            is_empty = bool(ok and df is not None and len(df) == 0)
            history.append({
                "attempt": attempt,
                "sql": sql,
                "ok": ok,
                "empty_result": is_empty,
                "error": err,
                "tables_used": tables_used,
            })

            # 若执行成功且非空（或已到最后一次尝试），直接返回
            if ok and (not is_empty or attempt == allowed_attempts or mode == "baseline"):
                return AgentResult(
                    mode=mode,
                    question=question,
                    sql=sql,
                    success=True,
                    df=df,
                    error="",
                    attempts=attempt,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    latency_sec=round(time.perf_counter() - t0, 3),
                    tables_used=tables_used,
                    linked_tables=linked_tables,
                    bridge_tables=bridge_tables,
                    token_reduction_pct=token_reduction,
                    history=history,
                )

            last_error = err if not ok else "EMPTY_RESULT"
            if attempt < allowed_attempts:
                messages.append({"role": "assistant", "content": f"```sql\n{sql}\n```"})
                if not ok:
                    retry_hint = (
                        f"上述 SQL 校验或执行失败，错误信息如下：\n{err}\n"
                        "请定位原因并修复 SQL，只输出修复后的 ```sql ... ``` 代码块。"
                    )
                else:
                    retry_hint = (
                        "上述 SQL 虽然语法正确，但在数据库中执行返回了 **0 行空结果**！\n"
                        "请重点检查：\n"
                        "1. WHERE / LIKE 条件里的字符串或时间格式是否与字段「样例值/枚举值」完全一致；\n"
                        "2. 是否多加了过严的过滤条件，或 JOIN 关联字段写错；\n"
                        "请修正后重新输出一条 ```sql ... ``` 代码块。"
                    )
                messages.append({"role": "user", "content": retry_hint})

        return AgentResult(
            mode=mode,
            question=question,
            sql=last_sql,
            success=False,
            df=None,
            error=last_error,
            attempts=allowed_attempts,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            latency_sec=round(time.perf_counter() - t0, 3),
            tables_used=last_tables,
            linked_tables=linked_tables,
            bridge_tables=bridge_tables,
            token_reduction_pct=token_reduction,
            history=history,
        )
