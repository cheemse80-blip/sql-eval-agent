# SQL-Eval-Agent

一个**轻量、开箱即用**的 **Text-to-SQL 数据分析与 A/B 统计学评测项目**（基于 `Python + DuckDB`）。

它不仅支持用自然语言直接查询本地数仓，更重要的是提供了一套完整的 **A/B 对照评测闭环**：用执行级结果比对 + **Bootstrap 95% 置信区间** + **精确 McNemar 配对检验** + **Badcase 自动归因**，定量验证你的 Prompt、业务语义层（Semantic Layer）和报错自愈机制到底有没有带来统计显著的提升。

---<img width="1342" height="730" alt="image" src="https://github.com/user-attachments/assets/c8aa974d-d8f7-4cea-9383-068d50162dc0" />


## 为什么做这个项目？（真实实测对比）

在真实企业数仓里，Text-to-SQL 最大的坑往往**不是 SQL 语法报错，而是“SQL 能跑通，但业务口径全算错”**（比如漏剔除内部测试账号、把散客 `NULL` 给 `INNER JOIN` 掉了、混淆 GMV 与净营收、算毛利率错用 `AVG`）。

以下是在本项目 24 道分层零售数仓评测题上，使用 **`deepseek-chat`** 实测的 A/B 对比结果：

| 评测指标 | Baseline（仅原始 DDL） | Agent（语义层 + 数据画像 + 自愈） | 变化 / 统计结论 |
| :--- | :---: | :---: | :---: |
| **SQL 可执行率** | 100.0% | 100.0% | 语法均无报错 |
| **执行准确率 (EX)** | **25.0%** (6/24) | **100.0%** (24/24) | **+75.0 pp** |
| **95% Bootstrap 置信区间** | `[8.3%, 41.7%]` | `[100.0%, 100.0%]` | 无重叠 |
| **McNemar 配对检验** | — | 逆转 +18 / 退步 0 | **$p = 0.00001$（高度显著）** |
| **单题平均耗时** | 0.72s | 0.76s | 几乎无额外延迟 |
| **24 题全量估算成本** | ¥0.0385 | ¥0.1372 | 约 1 毛 4 分钱 |

> Baseline 失败的 18 道题中，有 **15 题属于 `metric_definition_error`（SQL 跑通了但口径算错）**——这正是业务语义层与执行级评测的价值所在。

---

## 核心特性

* **零配置本地数仓**：内置 `scripts/build_db.py`，3 秒生成 5 张表、9.4 万+ 行高仿真零售 DuckDB 数仓（内置测试账号、散客空值、多状态订单等真实业务场景），无需搭建 MySQL / Hive / Docker。
* **一键自然语言查数**：通过 `scripts/ask.py` 在终端用中文提问，自动生成只读 DuckDB SQL 并美化输出查询结果。
* **开箱即用的 A/B 评测闭环**：同时运行 `baseline` 与 `agent` 两组对照，按**查询结果集等价**判分（忽略列别名、兼容浮点容差与 NULL），自动完成 6 类错误归因，并生成**单文件交互式 HTML 报告**（支持按逆转/退步/陷阱题筛选并展开对比 SQL）。
* **多模型兼容**：基于标准 OpenAI SDK，无缝支持 DeepSeek、通义千问、硅基流动、OpenAI 或本地 Ollama。

---

## 项目结构

```text
├── config/
│   └── semantic_layer.yaml      # 【核心配置】业务语义层：表关系、字段中文含义、官方指标口径、防坑规则
├── data/
│   └── benchmark.json           # 24 道分层评测题（basic / multi_join / metric_trap / window_advanced）与 Gold SQL
├── scripts/
│   ├── build_db.py              # 一键生成 DuckDB 仿真零售数仓（data/retail_dw.duckdb）
│   ├── verify_benchmark.py      # 校验 24 条 Gold SQL 在 DuckDB 中的可执行性
│   ├── ask.py                   # 命令行自然语言查数入口
│   └── run_eval.py              # 一键运行 A/B 统计学评测并生成 HTML 报告
├── src/
│   ├── schema_profiler.py       # 自动扫描 DuckDB 表结构、行数、空值率、低基数枚举值并拼接语义层
│   ├── sql_agent.py             # Text-to-SQL Agent 核心逻辑（System Prompt 定义、只读拦截、报错自愈）
│   ├── evaluator.py             # 结果集等价比对、Badcase 归因、Bootstrap 置信区间、McNemar 检验
│   └── report.py                # 交互式单文件 HTML 报告生成器（离线可直接打开）
├── .env.example                 # API Key 环境变量模板
└── requirements.txt             # Python 依赖清单
```

---

## 快速开始

### 1. 安装依赖并生成本地数据库
```bash
git clone https://github.com/cheemse80-blip/sql-eval-agent.git
cd sql-eval-agent
pip install -r requirements.txt

# 生成 5 张表、9.4 万+ 行仿真零售数仓（data/retail_dw.duckdb）
python scripts/build_db.py

# （可选）校验 24 道标准答案 Gold SQL 是否全部通过
python scripts/verify_benchmark.py
```

### 2. 配置 API Key（在哪里配置？）
在项目根目录复制 `.env.example` 为 `.env`，填入你的 API Key（`.env` 已在 `.gitignore` 中被忽略，不会被提交到 GitHub）：

```env
# DeepSeek 示例（默认）
OPENAI_API_KEY=sk-你的APIKey
OPENAI_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

**切换其他模型服务商示例**：
* **通义千问（DashScope）**：`OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`，`LLM_MODEL=qwen-plus`
* **OpenAI**：`OPENAI_BASE_URL=https://api.openai.com/v1`，`LLM_MODEL=gpt-4o-mini`
* **本地 Ollama**：`OPENAI_API_KEY=ollama`，`OPENAI_BASE_URL=http://localhost:11434/v1`，`LLM_MODEL=qwen2.5:14b`

> 代码会自动在 `src/sql_agent.py` 中的 `load_dotenv_file()` 加载根目录的 `.env` 文件，也支持直接通过系统环境变量传入。

### 3. 命令行自然语言查数
```bash
# Agent 模式（注入业务语义层 + 数据画像 + 只读校验 + 报错自愈）
python scripts/ask.py "统计 2025 年各商品品类的毛利额和毛利率"

# Baseline 模式（仅原始表结构，方便直观对比差异）
python scripts/ask.py "计算 2025 年全年的 GMV 和净营收" --mode baseline
```

### 4. 一键运行 A/B 统计学评测
```bash
# ① 离线模拟模式（不消耗 API，直接体验评测流程与 HTML 报告）
python scripts/run_eval.py --mock

# ② 真实 API 小规模试跑（先跑前 5 题）
python scripts/run_eval.py --limit 5

# ③ 真实 API 全量 24 题 A/B 评测
python scripts/run_eval.py
```
运行结束后，用浏览器直接打开生成的 `outputs/eval_report.html` 即可查看交互式评测与归因报告。

---

## 自定义指南：System Prompt 与语义层在哪里定义？

如果你想把这套框架改造成你自己的 Prompt 策略或接入自己的业务数据库，只需关注以下 3 个文件：

1. **System Prompt 在哪里定义？**
   * 位于 **`src/sql_agent.py`** 的 `TextToSQLAgent._build_system_prompt(self, mode)` 方法中：
     * `mode == "baseline"`：仅将 `src/schema_profiler.py` 生成的原始表名与字段名（DDL）拼入 System Prompt。
     * `mode == "agent"`：将**全局业务口径 + 官方指标定义 + 表结构与数据画像（空值率、低基数枚举值）**拼入 System Prompt，并在执行报错时将 DuckDB 报错信息回传给模型触发自愈重试（默认最多 2 次，可在 `run(..., max_retries=2)` 调整）。
2. **业务字段含义与指标口径在哪里维护？**
   * 位于 **`config/semantic_layer.yaml`**。直接修改其中的 `global_rules`（全局防坑规则）、`metrics`（指标公式与过滤条件）和 `tables`（表与字段说明）即可，无需改代码。
3. **如何自定义你自己的 A/B 评测题？**
   * 编辑 **`data/benchmark.json`**，按 `{"id", "category", "difficulty", "question", "gold_sql"}` 格式增删题目，然后运行 `python scripts/verify_benchmark.py` 确认每条 `gold_sql` 在 DuckDB 可正常执行即可。

---

## License

本项目基于 [MIT License](LICENSE) 开源。
