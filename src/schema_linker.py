"""
动态多表 Schema Linking + 外键关系图 BFS 自动补全器 (Dynamic Schema Linker)
同时支持：
  - DuckDB 数仓 + semantic_layer.yaml
  - SQLite 数据库（完美适配 BIRD-SQL 等多表真实 Benchmark）

核心流程：
1. 自动探查数据库所有表、字段、空值率、低基数枚举值及外键关系（SQLite 原生 PRAGMA / YAML 定义）
2. 混合词法/BM25 + 枚举值命中 + 指标别名匹配，对每张表打分，选出 Top-K 种子表
3. 在表外键无向图上运行 BFS 最短路径，自动补齐连接种子表所需的中间桥接表（Bridge Tables）
4. 输出精简上下文，并精确统计 Token 节省比例与召回诊断信息
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import yaml


def _tokenize(text: str) -> list[str]:
    """中英文混合轻量分词：英文按词切分，中文按 2-gram + 单字补充。"""
    if not text:
        return []
    text_low = text.lower()
    # 英文与数字标识符（拆分下划线）
    en_tokens = re.findall(r"[a-z0-9]+", text_low.replace("_", " "))
    # 连续中文片段
    zh_chunks = re.findall(r"[\u4e00-\u9fff]+", text_low)
    zh_tokens: list[str] = []
    for chunk in zh_chunks:
        if len(chunk) <= 2:
            zh_tokens.append(chunk)
        else:
            for i in range(len(chunk) - 1):
                zh_tokens.append(chunk[i : i + 2])
            if len(chunk) >= 3:
                for i in range(len(chunk) - 2):
                    zh_tokens.append(chunk[i : i + 3])
    return en_tokens + zh_tokens


@dataclass
class TableMetadata:
    name: str
    row_count: int = 0
    description: str = ""
    columns: list[dict[str, Any]] = field(default_factory=list)
    foreign_keys: list[tuple[str, str, str]] = field(default_factory=list)  # (src_col, tgt_table, tgt_col)
    metric_aliases: list[str] = field(default_factory=list)


@dataclass
class SchemaLinkResult:
    question: str
    total_tables: int
    seed_tables: list[str]
    bridge_tables: list[str]
    selected_tables: list[str]
    table_scores: dict[str, float]
    full_context_chars: int
    linked_context_chars: int
    token_reduction_pct: float
    linked_context: str


class DynamicSchemaLinker:
    """支持 DuckDB 和 SQLite (BIRD-SQL) 的动态 Schema Linking 与外键图谱补全器。"""

    def __init__(
        self,
        db_path: str | Path,
        dialect: str = "sqlite",
        semantic_yaml_path: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.dialect = dialect.lower()
        self.semantic: dict[str, Any] = {}
        if semantic_yaml_path and Path(semantic_yaml_path).exists():
            with open(semantic_yaml_path, "r", encoding="utf-8") as f:
                self.semantic = yaml.safe_load(f) or {}

        self.tables: dict[str, TableMetadata] = self._load_metadata()
        self.fk_graph: dict[str, set[str]] = self._build_fk_graph()
        self._idf: dict[str, float] = {}
        self._table_docs: dict[str, list[str]] = {}
        self._build_inverted_index()

    def _load_metadata(self) -> dict[str, TableMetadata]:
        if self.dialect == "sqlite":
            return self._load_sqlite_metadata()
        return self._load_duckdb_metadata()

    def _load_sqlite_metadata(self) -> dict[str, TableMetadata]:
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        cur = con.cursor()
        tbl_rows = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        result: dict[str, TableMetadata] = {}

        for (tbl,) in tbl_rows:
            q_tbl = f'"{tbl}"'
            row_count = cur.execute(f"SELECT COUNT(*) FROM {q_tbl}").fetchone()[0]
            col_info = cur.execute(f"PRAGMA table_info({q_tbl})").fetchall()
            fk_info = cur.execute(f"PRAGMA foreign_key_list({q_tbl})").fetchall()

            fks = [(row[3], row[2], row[4]) for row in fk_info if row[2]]
            cols = []
            # 大表采样枚举值避免慢查询
            sample_clause = "LIMIT 5000" if row_count > 50000 else ""
            for cid, cname, ctype, notnull, dflt, pk in col_info:
                q_col = f'"{cname}"'
                enum_vals: list[Any] = []
                sample_vals: list[Any] = []
                try:
                    if sample_clause:
                        distinct_rows = cur.execute(
                            f"SELECT DISTINCT {q_col} FROM (SELECT {q_col} FROM {q_tbl} WHERE {q_col} IS NOT NULL {sample_clause}) LIMIT 13"
                        ).fetchall()
                    else:
                        distinct_rows = cur.execute(
                            f"SELECT DISTINCT {q_col} FROM {q_tbl} WHERE {q_col} IS NOT NULL LIMIT 13"
                        ).fetchall()
                    if 0 < len(distinct_rows) <= 12:
                        enum_vals = [str(r[0])[:40] for r in distinct_rows]
                    elif len(distinct_rows) > 12:
                        # 高基数列保留 3 条非空样例值，帮助模型看清时间/日期/字符串格式
                        sample_vals = [str(r[0])[:35] for r in distinct_rows[:3]]
                except Exception:
                    enum_vals = []
                    sample_vals = []

                cols.append({
                    "name": cname,
                    "type": ctype or "TEXT",
                    "pk": bool(pk),
                    "description": "",
                    "enum_values": enum_vals,
                    "sample_values": sample_vals,
                })

            result[tbl] = TableMetadata(
                name=tbl,
                row_count=row_count,
                description="",
                columns=cols,
                foreign_keys=fks,
            )

        con.close()
        return result

    def _load_duckdb_metadata(self) -> dict[str, TableMetadata]:
        con = duckdb.connect(str(self.db_path), read_only=True)
        tbl_names = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        sem_tables = self.semantic.get("tables", {})
        sem_metrics = self.semantic.get("metrics", {})
        result: dict[str, TableMetadata] = {}

        for tbl in tbl_names:
            row_count = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            desc = con.execute(f"DESCRIBE {tbl}").fetchall()
            t_meta = sem_tables.get(tbl, {})
            col_desc_map = t_meta.get("columns", {})

            # 解析 YAML 中的外键声明 ("store_id -> dim_stores.store_id")
            fks: list[tuple[str, str, str]] = []
            for fk_str in t_meta.get("foreign_keys", []):
                m = re.match(r"\s*(\w+)\s*->\s*(\w+)\.(\w+)", fk_str)
                if m:
                    fks.append((m.group(1), m.group(2), m.group(3)))

            cols = []
            for col_name, col_type, *_ in desc:
                null_cnt = con.execute(f"SELECT COUNT(*) FROM {tbl} WHERE {col_name} IS NULL").fetchone()[0]
                distinct_cnt = con.execute(f"SELECT COUNT(DISTINCT {col_name}) FROM {tbl}").fetchone()[0]
                enum_vals: list[Any] = []
                if 0 < distinct_cnt <= 12:
                    vals = con.execute(
                        f"SELECT DISTINCT {col_name} FROM {tbl} WHERE {col_name} IS NOT NULL ORDER BY 1 LIMIT 12"
                    ).fetchall()
                    enum_vals = [str(v[0]) for v in vals]

                cols.append({
                    "name": col_name,
                    "type": col_type,
                    "null_rate": round(null_cnt / row_count, 4) if row_count else 0.0,
                    "description": col_desc_map.get(col_name, ""),
                    "enum_values": enum_vals,
                })

            # 关联指标别名（若指标定义里引用了本表字段则挂载到本表）
            col_names_set = {c["name"] for c in cols}
            m_aliases: list[str] = []
            for m_name, m_info in sem_metrics.items():
                expr = (m_info.get("sql_expression", "") + " " + m_info.get("definition", ""))
                if any(cn in expr for cn in col_names_set if cn not in ("order_id", "member_id", "store_id", "product_id")):
                    m_aliases.append(m_name)
                    m_aliases.extend(m_info.get("aliases", []))

            result[tbl] = TableMetadata(
                name=tbl,
                row_count=row_count,
                description=t_meta.get("description", ""),
                columns=cols,
                foreign_keys=fks,
                metric_aliases=list(set(m_aliases)),
            )

        con.close()
        return result

    def _build_fk_graph(self) -> dict[str, set[str]]:
        """构建无向表关系图（显式外键 + 同名 *_id 列弱关联兜底）。"""
        graph: dict[str, set[str]] = {t: set() for t in self.tables}
        table_lookup = {t.lower(): t for t in self.tables}

        for tbl, meta in self.tables.items():
            for _, tgt_tbl, _ in meta.foreign_keys:
                real_tgt = table_lookup.get(tgt_tbl.lower())
                if real_tgt and real_tgt != tbl:
                    graph[tbl].add(real_tgt)
                    graph[real_tgt].add(tbl)

        # 如果数据库未声明显式外键，用共享 *_id 列做弱关系兜底
        has_any_edge = any(len(v) > 0 for v in graph.values())
        if not has_any_edge:
            id_col_to_tables: dict[str, list[str]] = {}
            for tbl, meta in self.tables.items():
                for c in meta.columns:
                    cn = c["name"].lower()
                    if cn.endswith("id") and cn != "id":
                        id_col_to_tables.setdefault(cn, []).append(tbl)
            for _, tbls in id_col_to_tables.items():
                if 2 <= len(tbls) <= 4:
                    for i in range(len(tbls)):
                        for j in range(i + 1, len(tbls)):
                            graph[tbls[i]].add(tbls[j])
                            graph[tbls[j]].add(tbls[i])
        return graph

    def _build_inverted_index(self) -> None:
        df: dict[str, int] = {}
        n_docs = max(len(self.tables), 1)
        for tbl, meta in self.tables.items():
            bag: list[str] = []
            bag.extend(_tokenize(tbl) * 3)
            bag.extend(_tokenize(meta.description) * 2)
            for alias in meta.metric_aliases:
                bag.extend(_tokenize(alias) * 3)
            for c in meta.columns:
                bag.extend(_tokenize(c["name"]) * 2)
                bag.extend(_tokenize(c.get("description", "")))
                for ev in c.get("enum_values", []):
                    bag.extend(_tokenize(str(ev)))
            self._table_docs[tbl] = bag
            for tok in set(bag):
                df[tok] = df.get(tok, 0) + 1

        self._idf = {tok: math.log((n_docs + 1) / (cnt + 0.5)) + 1.0 for tok, cnt in df.items()}

    def _bfs_shortest_path(self, start: str, goal: str) -> list[str]:
        if start == goal:
            return [start]
        q: deque[list[str]] = deque([[start]])
        visited = {start}
        while q:
            path = q.popleft()
            curr = path[-1]
            for nxt in self.fk_graph.get(curr, set()):
                if nxt == goal:
                    return path + [nxt]
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(path + [nxt])
        return []

    def render_tables_context(self, table_names: list[str], evidence: str = "") -> str:
        """将选中的表清单渲染为供 LLM 使用的结构化上下文。"""
        lines: list[str] = []

        if self.semantic.get("global_rules"):
            lines.append("## 全局业务口径与防坑规则")
            for idx, rule in enumerate(self.semantic["global_rules"], 1):
                lines.append(f"{idx}. {rule}")

        if self.semantic.get("metrics"):
            lines.append("\n## 核心指标官方定义")
            for m_name, m in self.semantic["metrics"].items():
                expr = f" | `{m['sql_expression']}`" if m.get("sql_expression") else ""
                lines.append(f"- **{m_name}**：{m.get('definition', '')}{expr}")

        if evidence:
            lines.append(f"\n## 领域补充知识 (Evidence)\n- {evidence}")

        lines.append(f"\n## 已召回的相关表结构（共 {len(table_names)}/{len(self.tables)} 张表）")
        for tbl in table_names:
            meta = self.tables[tbl]
            lines.append(f"\n### 表 `{tbl}`（约 {meta.row_count:,} 行）")
            if meta.description:
                lines.append(f"- 说明：{meta.description}")
            if meta.foreign_keys:
                fk_text = "; ".join(f"{s} -> {t}.{tc}" for s, t, tc in meta.foreign_keys)
                lines.append(f"- 外键关系：{fk_text}")
            for c in meta.columns:
                extras = []
                if c.get("pk"):
                    extras.append("PK")
                if c.get("null_rate", 0) > 0:
                    extras.append(f"空值率={c['null_rate']*100:.1f}%")
                if c.get("enum_values"):
                    extras.append(f"枚举值={c['enum_values'][:8]}")
                elif c.get("sample_values"):
                    extras.append(f"样例值={c['sample_values'][:3]}")
                extra_s = f" [{'；'.join(extras)}]" if extras else ""
                desc_s = f": {c['description']}" if c.get("description") else ""
                lines.append(f"  - `{c['name']}` ({c['type']}){desc_s}{extra_s}")

        return "\n".join(lines)

    def link_schema(
        self,
        question: str,
        evidence: str = "",
        top_k: int = 4,
        required_tables: list[str] | None = None,
    ) -> SchemaLinkResult:
        """
        动态 Schema Linking 主入口：
        1. BM25 词法 + 枚举值精准命中打分
        2. 选取 Top-K 种子表
        3. 外键图 BFS 自动补齐桥接表
        """
        query_text = f"{question} {evidence}".strip()
        q_tokens = _tokenize(query_text)
        q_low = query_text.lower()

        scores: dict[str, float] = {}
        avg_dl = sum(len(d) for d in self._table_docs.values()) / max(len(self._table_docs), 1)
        k1, b = 1.5, 0.75

        for tbl, doc in self._table_docs.items():
            tf_map: dict[str, int] = {}
            for tok in doc:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            dl = len(doc)
            score = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf > 0:
                    idf = self._idf.get(qt, 1.0)
                    score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(avg_dl, 1.0)))

            # 精准子串加权：表名/枚举值/指标别名直接出现在问题中时给强加分
            meta = self.tables[tbl]
            if tbl.lower() in q_low:
                score += 6.0
            for alias in meta.metric_aliases:
                if alias.lower() in q_low:
                    score += 5.0
            for c in meta.columns:
                if c["name"].lower() in q_low and len(c["name"]) >= 3:
                    score += 3.0
                for ev in c.get("enum_values", []):
                    ev_s = str(ev).lower()
                    if len(ev_s) >= 2 and ev_s in q_low:
                        score += 4.5

            scores[tbl] = round(score, 3)

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        seed_tables = [t for t, sc in ranked[:top_k] if sc > 0]
        if not seed_tables:
            seed_tables = [t for t, _ in ranked[:top_k]]

        selected = list(seed_tables)
        bridge_tables: list[str] = []

        # 外键图 BFS 补齐种子表之间的最短连接路径
        for i in range(len(seed_tables)):
            for j in range(i + 1, len(seed_tables)):
                path = self._bfs_shortest_path(seed_tables[i], seed_tables[j])
                for node in path:
                    if node not in selected:
                        selected.append(node)
                        bridge_tables.append(node)

        # 若业务存在全局强制依赖表（如 retail_dw 的 dim_members 测试账号过滤），按需补入
        for req in required_tables or []:
            if req in self.tables and req not in selected:
                selected.append(req)
                bridge_tables.append(req)

        full_ctx = self.render_tables_context(sorted(self.tables.keys()), evidence=evidence)
        linked_ctx = self.render_tables_context(selected, evidence=evidence)
        reduction = round((1.0 - len(linked_ctx) / max(len(full_ctx), 1)) * 100, 1)

        return SchemaLinkResult(
            question=question,
            total_tables=len(self.tables),
            seed_tables=seed_tables,
            bridge_tables=bridge_tables,
            selected_tables=selected,
            table_scores=scores,
            full_context_chars=len(full_ctx),
            linked_context_chars=len(linked_ctx),
            token_reduction_pct=max(reduction, 0.0),
            linked_context=linked_ctx,
        )
