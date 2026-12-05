"""
Text-to-SQL Data Agent（支持 Baseline 裸奔模式 vs Agent 语义层+自愈模式）
兼容 DeepSeek API 及任意 OpenAI 兼容接口。
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from openai import OpenAI

from src.schema_profiler import build_raw_ddl_context, build_semantic_context


FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|PRAGMA)\b",
    re.IGNORECASE,
)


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
    # 优先匹配 ```sql ... ``` 代码块
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    sql = match.group(1).strip() if match else text.strip()
    # 去掉末尾多余分号
    sql = sql.rstrip(";").strip()
    return sql


def validate_readonly_sql(sql: str) -> tuple[bool, str]:
    """只读安全拦截：仅允许 SELECT / WITH 查询，禁止任何写操作或 DDL。"""
    if not sql:
        return False, "Empty SQL generated."
    cleaned = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL).strip()
    upper_head = cleaned.lstrip("(").upper()
    if not (upper_head.startswith("SELECT") or upper_head.startswith("WITH")):
        return False, "Only SELECT / WITH read-only queries are allowed."
    forbidden = FORBIDDEN_SQL_PATTERN.search(cleaned)
    if forbidden:
        return False, f"Forbidden SQL keyword detected: {forbidden.group(1)}"
    return True, ""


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
    history: list[dict[str, Any]] = field(default_factory=list)


class TextToSQLAgent:
    """支持 baseline（仅原始 DDL）与 agent（语义层 + 安全校验 + 报错自愈）双模式。"""

    def __init__(
        self,
        db_path: str | Path,
        semantic_yaml_path: str | Path,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.semantic_yaml_path = Path(semantic_yaml_path)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
        self.model = model or os.getenv("LLM_MODEL", "deepseek-chat")
        self.temperature = temperature

        self._raw_context = build_raw_ddl_context(self.db_path)
        self._semantic_context = build_semantic_context(self.db_path, self.semantic_yaml_path)
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            if not self.api_key or self.api_key == "your_api_key_here":
                raise ValueError(
                    "未检测到有效的 OPENAI_API_KEY！请在项目根目录创建 .env 文件并填入你的 DeepSeek API Key。"
                )
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _build_system_prompt(self, mode: str) -> str:
        if mode == "baseline":
            return (
                "你是一名数据分析师，请根据下方 DuckDB 表结构将用户的自然语言问题转化为可执行的 DuckDB SQL。\n"
                "要求：\n"
                "1. 只输出一条 SELECT 或 WITH 查询 SQL，并用 ```sql ... ``` 包裹，不要输出多余解释。\n"
                "2. 确保表名、字段名与下方表结构完全一致。\n\n"
                f"{self._raw_context}"
            )
        return (
            "你是一名资深数仓工程师与 DuckDB SQL 专家，请严格遵循下方的【全局业务口径】、【核心指标官方定义】"
            "以及【表结构与数据分布画像】，将用户问题转化为精准、高效、只读的 DuckDB SQL。\n"
            "输出要求：\n"
            "1. 只输出一条 SELECT 或 WITH 查询 SQL，并用 ```sql ... ``` 包裹，不要输出多余解释。\n"
            "2. 严格落实测试账号剔除、散客 LEFT JOIN、指标分子分母口径及小数位保留规则。\n"
            "3. 涉及除法时使用 NULLIF(..., 0) 防止除零错误。\n\n"
            f"{self._semantic_context}"
        )

    def _execute_sql(self, sql: str) -> tuple[bool, pd.DataFrame | None, str]:
        ok, err = validate_readonly_sql(sql)
        if not ok:
            return False, None, f"UNSAFE_SQL: {err}"
        try:
            con = duckdb.connect(str(self.db_path), read_only=True)
            df = con.execute(sql).df()
            con.close()
            return True, df, ""
        except Exception as exc:
            return False, None, str(exc)

    def run(self, question: str, mode: str = "agent", max_retries: int = 2) -> AgentResult:
        """
        执行 Text-to-SQL：
        - mode='baseline': 仅原始 DDL，单次生成，不重试
        - mode='agent': 注入业务语义层 + 数据画像 + 安全校验 + 最多 max_retries 次报错自愈重试
        """
        t0 = time.perf_counter()
        system_prompt = self._build_system_prompt(mode)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"请为以下业务问题编写 DuckDB SQL：\n{question}"},
        ]

        allowed_attempts = 1 if mode == "baseline" else (1 + max_retries)
        total_prompt_tokens = 0
        total_completion_tokens = 0
        history: list[dict[str, Any]] = []
        last_sql = ""
        last_error = ""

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
            ok, df, err = self._execute_sql(sql)
            history.append({"attempt": attempt, "sql": sql, "ok": ok, "error": err})

            if ok:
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
                    history=history,
                )

            last_error = err
            if attempt < allowed_attempts:
                messages.append({"role": "assistant", "content": f"```sql\n{sql}\n```"})
                messages.append({
                    "role": "user",
                    "content": (
                        f"上述 SQL 在 DuckDB 执行失败，错误信息如下：\n{err}\n"
                        "请定位报错原因并修复 SQL，只输出修复后的 ```sql ... ``` 代码块。"
                    ),
                })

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
            history=history,
        )
