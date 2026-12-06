# SQL-Eval-Agent

一个**轻量、开箱即用、面向生产与评测闭环**的 **Text-to-SQL Data Agent 与 A/B 统计学评测框架**（支持 `DuckDB` 与 `SQLite / BIRD-SQL` 双引擎）。

融合 AI 数据工程与统计学评测两大核心能力：
- **上游（数据工程与上下文检索）**：自动 Schema 画像（空值率、低基数枚举值、高基数格式样例值）+ 业务语义层（`semantic_layer.yaml`）+ **动态多表 Schema Linking（BM25 + 枚举值精准加权 + 外键无向图 BFS 自动补齐桥接表）**；
- **中游（工业级 Agent 护栏）**：基于 **`sqlglot` 的 SQL AST 静态解析拦截**（禁止多语句与写操作、执行前表名幻觉检测、表级血缘提取）+ **执行报错与空结果双触发自愈反思（Self-Correction）**；
- **下游（统计学 A/B 评测与 EDD 闭环）**：列顺序无关的执行级结果集比对（EX）+ **Bootstrap 95% 置信区间** + **精确 McNemar 配对检验** + **6 类 Badcase 自动归因** + **单文件交互式 HTML 报告**。

---

<img width="1342" height="730" alt="SQL-Eval-Agent 交互式评测报告预览" src="https://github.com/user-attachments/assets/c8aa974d-d8f7-4cea-9383-068d50162dc0" />


## 实测战绩（基于 `deepseek-chat` 真实 API 跑分）

### 1. 跨 4 域真实多表基准：BIRD-SQL Mini-Dev（39 张真实业务表，60 道官方难题）

| 评测指标 | Baseline（全量原始 DDL） | Agent Linked（动态召回 + 样例值 + AST + 自愈） | 变化 / 统计结论 |
| :--- | :---: | :---: | :---: |
| **执行准确率 (EX)** | **40.0%** (24/60) | **71.7%** (43/60) | **+31.7 pp** |
| **95% Bootstrap 置信区间** | `[28.3%, 51.7%]` | `[60.0%, 83.3%]` | 区间完全分离 |
| **McNemar 精确配对检验** | — | 逆转 **+22** / 退步 **-3** | **$p = 0.00016$（高度显著）** |
| **平均单题耗时 / 60 题总成本** | 1.38s / ¥0.08 | **0.52s** / ¥0.24 | 更快、低成本 |

**各业务域拆解**：

| 真实数据库 | 表数 | 表级召回率 | 上下文压缩 | Baseline | Agent Linked | 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `formula_1`（F1 赛事） | 13 | **96.8%** | -50.9% | 20.0% | **73.3%** | **+53.3 pp** |
| `financial`（银行金融风控） | 8 | **94.1%** | -40.9% | 26.7% | **66.7%** | **+40.0 pp** |
| `codebase_community`（技术社区） | 8 | **92.6%** | -34.9% | 46.7% | **80.0%** | **+33.3 pp** |
| `superhero`（属性关系网） | 10 | **97.8%** | -28.2% | 66.7% | **66.7%** | +0.0 pp |

### 2. 企业口径陷阱数仓：DuckDB 仿真零售数仓（5 张表、9.4 万行，24 道分层题）

| 评测指标 | Baseline（仅原始 DDL） | Agent（语义层 + 数据画像 + AST 自愈） | 变化 / 统计结论 |
| :--- | :---: | :---: | :---: |
| **SQL 可执行率** | 100.0% | 100.0% | 语法均无报错 |
| **执行准确率 (EX)** | **25.0%** (6/24) | **100.0%** (24/24) | **+75.0 pp** |
| **McNemar 精确配对检验** | — | 逆转 **+18** / 退步 **0** | **$p = 0.00001$（高度显著）** |

> Baseline 失败的 18 题中，有 **15 题属于“SQL 能跑通但业务口径算错”**（如漏剔除内部测试账号、把散客 `NULL` 给 `INNER JOIN` 掉、混淆 GMV 与净营收等）。

---

## 项目结构

```text
├── config/
│   └── semantic_layer.yaml      # 业务语义层：表关系、字段中文含义、官方指标口径、防坑规则
├── data/
│   └── benchmark.json           # 24 道分层零售数仓评测题与 Gold SQL
├── scripts/
│   ├── build_db.py              # 一键生成 DuckDB 仿真零售数仓（5 表 9.4 万行）
│   ├── verify_benchmark.py      # 校验 Gold SQL 在 DuckDB 中的可执行性
│   ├── ask.py                   # 命令行自然语言查数入口
│   ├── run_eval.py              # 零售数仓 A/B 统计学评测与 HTML 报告
│   ├── setup_bird.py            # 一键下载解压官方 BIRD-SQL Mini-Dev（11 库 75 表 500 题）
│   └── run_bird_eval.py         # BIRD-SQL 单库 / 跨多库 Schema Linking 与 A/B 统计学评测
├── src/
│   ├── schema_profiler.py       # DuckDB 自动画像与语义层上下文构建
│   ├── schema_linker.py         # 动态多表 Schema Linking（BM25 + 枚举/样例值 + 外键图 BFS）
│   ├── sql_guard.py             # 基于 sqlglot 的 SQL AST 安全护栏、幻觉拦截与血缘解析
│   ├── sql_agent.py             # Text-to-SQL Agent（双引擎、System Prompt、报错/空结果自愈）
│   ├── evaluator.py             # 列顺序无关结果集比对、6 类错误归因、Bootstrap CI、McNemar 检验
│   └── report.py                # 单文件交互式 HTML 评测报告生成器（离线可直接打开）
├── .env.example                 # API Key 环境变量模板
└── requirements.txt             # Python 依赖清单
```

---

## 快速开始

### 1. 安装依赖
```bash
git clone https://github.com/cheemse80-blip/sql-eval-agent.git
cd sql-eval-agent
pip install -r requirements.txt
```

### 2. 配置 API Key（在哪里配置？）
在项目根目录复制 `.env.example` 为 `.env`，填入你的 API Key（`.env` 已在 `.gitignore` 中被忽略，不会被提交）：

```env
# DeepSeek 示例（默认）
OPENAI_API_KEY=sk-你的APIKey
OPENAI_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

同样兼容任意 OpenAI 格式接口：
* **通义千问**：`OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`，`LLM_MODEL=qwen-plus`
* **OpenAI**：`OPENAI_BASE_URL=https://api.openai.com/v1`，`LLM_MODEL=gpt-4o-mini`
* **本地 Ollama**：`OPENAI_API_KEY=ollama`，`OPENAI_BASE_URL=http://localhost:11434/v1`，`LLM_MODEL=qwen2.5:14b`

### 3. 运行零售数仓（DuckDB）查数与 A/B 评测
```bash
# 生成本地 DuckDB 仿真零售数仓
python scripts/build_db.py

# 命令行自然语言查数
python scripts/ask.py "统计 2025 年各商品品类的毛利额和毛利率"
python scripts/ask.py "计算 2025 年全年的 GMV 和净营收" --mode baseline

# 跑 A/B 统计学评测（--mock 为离线模拟模式，去掉即调用真实 API）
python scripts/run_eval.py --mock
python scripts/run_eval.py
```

### 4. 运行 BIRD-SQL 多表真实基准评测（11 库 75 表 500 题）
```bash
# 一键下载并解压官方 BIRD Mini-Dev 数据集到 data/bird/
python scripts/setup_bird.py

# 零 API 消耗：测试全部 11 库（75 张表）的 Schema Linking 召回率与上下文压缩率
python scripts/run_bird_eval.py --dbs all --per-db 0 --linking-only

# 跨 4 大多表业务域联合 A/B 实测（39 张表，共 60 题，生成 outputs/bird_multi_4dbs_report.html）
python scripts/run_bird_eval.py --dbs formula_1,superhero,financial,codebase_community --per-db 15
```

---

## 自定义指南：System Prompt 与语义层在哪里定义？

1. **System Prompt 在哪里定义？**
   * 位于 **`src/sql_agent.py`** 的 `TextToSQLAgent._build_system_prompt()` 方法：
     * `baseline` 模式：仅注入原始表结构（DDL）。
     * `agent` / `agent_linked` 模式：注入业务口径/领域知识 + 数据画像（枚举值 & 高基数样例值），并开启严格列返回约束、AST 护栏与报错/空结果自愈重试。
2. **SQL AST 安全护栏与动态 Schema Linking 在哪里？**
   * `src/sql_guard.py`：基于 `sqlglot` 解析 AST，负责只读校验、多语句拦截、执行前表名幻觉拦截与表级血缘解析。
   * `src/schema_linker.py`：负责 BM25 + 枚举值加权召回 Top-K 种子表，并用外键图 BFS 自动补齐桥接表。
3. **如何接入你自己的业务口径与评测题？**
   * 修改 `config/semantic_layer.yaml` 维护表关系和指标定义，修改 `data/benchmark.json` 增删评测题，运行 `python scripts/verify_benchmark.py` 验证即可。

---

## License

本项目基于 [MIT License](LICENSE) 开源。
