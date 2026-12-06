"""
交互式单文件 HTML 评测报告生成器（零外部 CDN 依赖，离线直接打开）
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any


CAT_LABELS = {
    "basic": "基础查询 (Basic)",
    "multi_join": "多表关联 (Multi-Join)",
    "metric_trap": "业务口径陷阱 (Metric Trap)",
    "window_advanced": "窗口与进阶分析 (Window)",
    "simple": "简单题 (Simple)",
    "moderate": "中等题 (Moderate)",
    "challenging": "困难题 (Challenging)",
}

ERR_LABELS = {
    "passed": "执行且结果正确",
    "metric_definition_error": "业务口径/数值偏差",
    "row_or_col_mismatch": "行列维度/过滤条件偏差",
    "schema_hallucination": "表或字段幻觉",
    "syntax_or_runtime_error": "SQL 语法/运行报错",
    "empty_result": "空结果集",
    "unsafe_sql": "只读安全拦截",
}


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def generate_html_report(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    output_path: str | Path,
    model_name: str = "deepseek-chat",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    b = summary["baseline"]
    a = summary["agent"]
    mc = summary["mcnemar"]
    delta_pp = summary["delta_accuracy"] * 100

    # 类别对比条形图 HTML
    cat_rows_html = []
    preferred_order = ["basic", "multi_join", "metric_trap", "window_advanced", "simple", "moderate", "challenging"]
    ordered_cats = [c for c in preferred_order if c in summary["by_category"]] + [
        c for c in summary["by_category"] if c not in preferred_order
    ]
    for cat in ordered_cats:
        info = summary["by_category"][cat]
        label = CAT_LABELS.get(cat, cat)
        b_w = info["baseline_acc"] * 100
        a_w = info["agent_acc"] * 100
        d_pp = info["delta"] * 100
        delta_cls = "pos" if d_pp > 0 else ("neg" if d_pp < 0 else "neu")
        cat_rows_html.append(f"""
        <div class="cat-row">
          <div class="cat-label">
            <span>{html.escape(label)}</span>
            <span class="badge {delta_cls}">{d_pp:+.1f} pp (n={info['count']})</span>
          </div>
          <div class="bar-group">
            <div class="bar-line">
              <span class="bar-tag">Baseline</span>
              <div class="bar-track"><div class="bar-fill baseline" style="width:{b_w:.1f}%"></div></div>
              <span class="bar-val">{b_w:.1f}%</span>
            </div>
            <div class="bar-line">
              <span class="bar-tag">Agent</span>
              <div class="bar-track"><div class="bar-fill agent" style="width:{a_w:.1f}%"></div></div>
              <span class="bar-val">{a_w:.1f}%</span>
            </div>
          </div>
        </div>
        """)

    # 错误归因对比表
    all_err_keys = [
        "metric_definition_error",
        "row_or_col_mismatch",
        "schema_hallucination",
        "syntax_or_runtime_error",
        "empty_result",
        "unsafe_sql",
    ]
    err_rows_html = []
    for k in all_err_keys:
        bc = b["error_distribution"].get(k, 0)
        ac = a["error_distribution"].get(k, 0)
        if bc == 0 and ac == 0:
            continue
        err_rows_html.append(f"""
        <tr>
          <td>{html.escape(ERR_LABELS.get(k, k))}</td>
          <td class="num">{bc}</td>
          <td class="num">{ac}</td>
          <td class="num {'pos' if ac < bc else ('neg' if ac > bc else '')}">{ac - bc:+d}</td>
        </tr>
        """)
    if not err_rows_html:
        err_rows_html.append('<tr><td colspan="4" style="text-align:center;color:#94a3b8;">无错误样本</td></tr>')

    # 逐题详情行
    case_rows_html = []
    for r in records:
        b_ok = r["baseline"]["match_ok"]
        a_ok = r["agent"]["match_ok"]
        if not b_ok and a_ok:
            outcome = "improved"
            outcome_badge = '<span class="pill improved">Agent 逆转</span>'
        elif b_ok and not a_ok:
            outcome = "regressed"
            outcome_badge = '<span class="pill regressed">Agent 退步</span>'
        elif b_ok and a_ok:
            outcome = "both_pass"
            outcome_badge = '<span class="pill pass">双双通过</span>'
        else:
            outcome = "both_fail"
            outcome_badge = '<span class="pill fail">双双失败</span>'

        b_err = ERR_LABELS.get(r["baseline"]["error_type"], r["baseline"]["error_type"])
        a_err = ERR_LABELS.get(r["agent"]["error_type"], r["agent"]["error_type"])

        case_rows_html.append(f"""
        <tr class="case-row" data-outcome="{outcome}" data-category="{html.escape(r['category'])}">
          <td><strong>{html.escape(r['id'])}</strong><br><span class="sub">{html.escape(r['category'])}</span></td>
          <td>
            <div class="q-text">{html.escape(r['question'])}</div>
            <details class="sql-details">
              <summary>查看 SQL 对比与诊断细节</summary>
              <div class="sql-grid">
                <div>
                  <div class="sql-title">Gold SQL</div>
                  <pre>{html.escape(r['gold_sql'])}</pre>
                </div>
                <div>
                  <div class="sql-title">Baseline SQL ({html.escape(b_err)})</div>
                  <pre>{html.escape(r['baseline']['sql'] or '-- EMPTY --')}</pre>
                  {f"<div class='err-msg'>{html.escape(r['baseline']['error'] or r['baseline']['match_detail'])}</div>" if not b_ok else ""}
                </div>
                <div>
                  <div class="sql-title">Agent SQL (重试 {r['agent']['attempts']-1} 次 | {html.escape(a_err)})</div>
                  <pre>{html.escape(r['agent']['sql'] or '-- EMPTY --')}</pre>
                  {f"<div class='err-msg'>{html.escape(r['agent']['error'] or r['agent']['match_detail'])}</div>" if not a_ok else ""}
                </div>
              </div>
            </details>
          </td>
          <td>{'✅' if b_ok else '❌'} <span class="sub">{html.escape(b_err)}</span></td>
          <td>{'✅' if a_ok else '❌'} <span class="sub">{html.escape(a_err)}</span></td>
          <td>{outcome_badge}</td>
        </tr>
        """)

    sig_badge_cls = "pos" if mc["significant_005"] else "neu"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SQL-Eval-Agent A/B 评测与统计归因报告</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --accent: #38bdf8; --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.55;
  }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 24px; border-bottom: 1px solid var(--border); padding-bottom: 16px; }}
  h1 {{ margin: 0; font-size: 26px; letter-spacing: -0.3px; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-top: 6px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}
  .kpi-title {{ color: var(--muted); font-size: 13px; margin-bottom: 8px; }}
  .kpi-val {{ font-size: 28px; font-weight: 700; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .two-col {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 16px; margin-bottom: 24px; }}
  h2 {{ font-size: 17px; margin: 0 0 14px 0; }}
  .cat-row {{ margin-bottom: 14px; }}
  .cat-label {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; }}
  .bar-line {{ display: grid; grid-template-columns: 64px 1fr 48px; align-items: center; gap: 8px; margin-bottom: 4px; font-size: 12px; }}
  .bar-tag {{ color: var(--muted); }}
  .bar-track {{ height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-fill.baseline {{ background: #64748b; }}
  .bar-fill.agent {{ background: linear-gradient(90deg, #38bdf8, #22c55e); }}
  .bar-val {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .pos {{ color: #4ade80; }}
  .neg {{ color: #f87171; }}
  .neu {{ color: #cbd5e1; }}
  .badge.pos {{ background: rgba(34,197,94,0.16); color: #4ade80; }}
  .badge.neg {{ background: rgba(239,68,68,0.16); color: #f87171; }}
  .badge.neu {{ background: rgba(148,163,184,0.16); color: #cbd5e1; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(15,23,42,0.45); }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .filters {{ display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }}
  .filter-btn {{
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 13px;
  }}
  .filter-btn.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }}
  .pill {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; }}
  .pill.improved {{ background: rgba(34,197,94,0.18); color: #4ade80; }}
  .pill.regressed {{ background: rgba(239,68,68,0.18); color: #f87171; }}
  .pill.pass {{ background: rgba(56,189,248,0.15); color: #38bdf8; }}
  .pill.fail {{ background: rgba(245,158,11,0.16); color: #fbbf24; }}
  .sub {{ color: var(--muted); font-size: 12px; }}
  .q-text {{ font-weight: 500; margin-bottom: 6px; }}
  details.sql-details summary {{ cursor: pointer; color: var(--accent); font-size: 12px; }}
  .sql-grid {{ display: grid; grid-template-columns: 1fr; gap: 8px; margin-top: 8px; }}
  .sql-title {{ font-size: 12px; color: var(--muted); margin-bottom: 3px; }}
  pre {{ margin: 0; padding: 10px; background: #0b1220; border: 1px solid #1e293b; border-radius: 8px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-all; }}
  .err-msg {{ margin-top: 4px; font-size: 12px; color: #fca5a5; }}
  .stat-box {{ margin-top: 12px; padding: 12px; background: #0f172a; border-radius: 8px; font-size: 13px; }}
  @media (max-width: 900px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .two-col {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>SQL-Eval-Agent · A/B 统计学评测与归因报告</h1>
      <div class="meta">模型：{html.escape(model_name)} ｜ 评测样本：n = {summary['n_cases']} ｜ 生成时间：{now_str}</div>
    </div>
    <div class="badge {sig_badge_cls}">McNemar p = {mc['p_value']} · {html.escape(mc['verdict'])}</div>
  </header>

  <section class="kpi-grid">
    <div class="card">
      <div class="kpi-title">Baseline 执行准确率</div>
      <div class="kpi-val">{_pct(b['accuracy']['mean'])}</div>
      <div class="kpi-sub">95% Bootstrap CI: [{_pct(b['accuracy']['ci_low'])}, {_pct(b['accuracy']['ci_high'])}]</div>
      <div class="kpi-sub">SQL 可执行率: {_pct(b['valid_sql_rate']['mean'])} ({b['pass_count']}/{b['total']} 通过)</div>
    </div>
    <div class="card">
      <div class="kpi-title">Agent（语义层+自愈）准确率</div>
      <div class="kpi-val pos">{_pct(a['accuracy']['mean'])}</div>
      <div class="kpi-sub">95% Bootstrap CI: [{_pct(a['accuracy']['ci_low'])}, {_pct(a['accuracy']['ci_high'])}]</div>
      <div class="kpi-sub">SQL 可执行率: {_pct(a['valid_sql_rate']['mean'])} ({a['pass_count']}/{a['total']} 通过)</div>
    </div>
    <div class="card">
      <div class="kpi-title">相对提升 & 配对检验</div>
      <div class="kpi-val {'pos' if delta_pp > 0 else 'neg'}">{delta_pp:+.1f} pp</div>
      <div class="kpi-sub">Agent 逆转: +{mc['improved']} 题 ｜ 退步: -{mc['regressed']} 题</div>
      <div class="kpi-sub">精确 McNemar p-value = {mc['p_value']}</div>
    </div>
    <div class="card">
      <div class="kpi-title">效率与估算成本 (CNY)</div>
      <div class="kpi-val">¥{a['estimated_cost_cny']:.4f}</div>
      <div class="kpi-sub">Baseline 均耗时 {b['avg_latency_sec']}s (¥{b['estimated_cost_cny']:.4f})</div>
      <div class="kpi-sub">Agent 均耗时 {a['avg_latency_sec']}s · 平均尝试 {a['avg_attempts']} 次</div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>分场景准确率对比（Baseline vs Agent）</h2>
      {''.join(cat_rows_html)}
    </div>
    <div class="card">
      <h2>Badcase 自动错误归因对比</h2>
      <table>
        <thead><tr><th>错误类型</th><th class="num">Baseline</th><th class="num">Agent</th><th class="num">变化</th></tr></thead>
        <tbody>{''.join(err_rows_html)}</tbody>
      </table>
      <div class="stat-box">
        <strong>统计结论解读：</strong><br/>
        在 {summary['n_cases']} 道配对评测题中，Baseline 错而 Agent 对的题数 <b>b = {mc['improved']}</b>，Baseline 对而 Agent 错的题数 <b>c = {mc['regressed']}</b>。
        双侧精确 McNemar 检验 <b>p = {mc['p_value']}</b>（{html.escape(mc['verdict'])}）。
      </div>
    </div>
  </section>

  <section class="card">
    <h2>逐题评测明细与 SQL 归因</h2>
    <div class="filters">
      <button class="filter-btn active" onclick="filterRows('all', this)">全部 ({summary['n_cases']})</button>
      <button class="filter-btn" onclick="filterRows('improved', this)">Agent 逆转提升 ({mc['improved']})</button>
      <button class="filter-btn" onclick="filterRows('regressed', this)">Agent 退步 ({mc['regressed']})</button>
      <button class="filter-btn" onclick="filterRows('both_fail', this)">双双失败 ({mc['both_fail']})</button>
      <button class="filter-btn" onclick="filterRows('metric_trap', this)">业务口径陷阱题</button>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:90px;">题号</th>
          <th>业务问题与 SQL 对比</th>
          <th style="width:150px;">Baseline</th>
          <th style="width:150px;">Agent</th>
          <th style="width:110px;">对照结果</th>
        </tr>
      </thead>
      <tbody>
        {''.join(case_rows_html)}
      </tbody>
    </table>
  </section>
</div>
<script>
function filterRows(mode, btn) {{
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.case-row').forEach(row => {{
    const outcome = row.dataset.outcome;
    const cat = row.dataset.category;
    const show = (mode === 'all') || (mode === outcome) || (mode === cat);
    row.style.display = show ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path
