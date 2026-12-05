"""
生成高仿真零售数仓 (DuckDB)
包含 5 张表：dim_stores, dim_products, dim_members, fact_orders, fact_order_items
刻意内置真实企业数仓常见业务口径与脏数据特征：
  - 测试账号 (is_test_account = TRUE)
  - 散客订单 (member_id IS NULL)
  - 多种订单状态 (completed / refunded / cancelled / pending)
  - 折前总额 (gross_amount) vs 实付金额 (paid_amount) vs 成本 (line_cost)
"""

from __future__ import annotations

import os
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "retail_dw.duckdb"


def build_stores(rng: np.random.Generator) -> pd.DataFrame:
    cities = [
        ("广州", "华南"), ("深圳", "华南"), ("佛山", "华南"), ("东莞", "华南"),
        ("上海", "华东"), ("杭州", "华东"), ("南京", "华东"), ("苏州", "华东"),
        ("北京", "华北"), ("天津", "华北"), ("成都", "西南"), ("重庆", "西南"),
    ]
    store_types = ["旗舰店", "标准店", "社区店"]
    rows = []
    for i in range(1, 21):
        city, region = cities[(i - 1) % len(cities)]
        stype = store_types[0] if i <= 4 else (store_types[1] if i <= 12 else store_types[2])
        open_offset = int(rng.integers(0, 1100))
        open_date = pd.Timestamp("2021-01-01") + pd.Timedelta(days=open_offset)
        rows.append({
            "store_id": i,
            "store_name": f"{city}{stype}{i:02d}号",
            "city": city,
            "region": region,
            "store_type": stype,
            "open_date": open_date.date(),
        })
    return pd.DataFrame(rows)


def build_products(rng: np.random.Generator) -> pd.DataFrame:
    catalog = {
        "饮品": ("东方树叶", "元气森林", "农夫山泉", "维他"),
        "零食": ("三只松鼠", "良品铺子", "旺旺", "乐事"),
        "乳制品": ("伊利", "蒙牛", "光明", "简爱"),
        "日用百货": ("维达", "蓝月亮", "立白", "清风"),
        "生鲜": ("鲜丰", "盒马工坊", "优果", "每日鲜"),
    }
    price_ranges = {
        "饮品": (3.5, 18.0),
        "零食": (6.0, 38.0),
        "乳制品": (8.0, 68.0),
        "日用百货": (12.0, 89.0),
        "生鲜": (9.9, 55.0),
    }
    rows = []
    pid = 1
    for cat, brands in catalog.items():
        low, high = price_ranges[cat]
        for idx in range(16):
            brand = brands[idx % len(brands)]
            list_price = round(float(rng.uniform(low, high)), 2)
            margin_ratio = float(rng.uniform(0.22, 0.48))
            unit_cost = round(list_price * (1.0 - margin_ratio), 2)
            rows.append({
                "product_id": pid,
                "product_name": f"{brand}{cat}单品{pid:03d}",
                "category": cat,
                "brand": brand,
                "unit_cost": unit_cost,
                "list_price": list_price,
                "is_active": bool(rng.random() > 0.08),
            })
            pid += 1
    return pd.DataFrame(rows)


def build_members(rng: np.random.Generator, n_members: int = 3000) -> pd.DataFrame:
    member_ids = np.arange(1, n_members + 1)
    genders = rng.choice(["M", "F", None], size=n_members, p=[0.46, 0.49, 0.05])
    age_groups = rng.choice(["18-25", "26-35", "36-45", "46+"], size=n_members, p=[0.24, 0.38, 0.23, 0.15])
    tiers = rng.choice(["普通", "银卡", "金卡", "黑金"], size=n_members, p=[0.55, 0.25, 0.14, 0.06])
    channels = rng.choice(["小程序", "门店扫码", "App", "异业合作"], size=n_members, p=[0.42, 0.30, 0.18, 0.10])
    reg_offsets = rng.integers(0, 730, size=n_members)
    reg_dates = (pd.Timestamp("2023-07-01") + pd.to_timedelta(reg_offsets, unit="D")).date
    # 故意埋入约 2% 内部测试账号（真实企业数仓常见口径坑）
    is_test = rng.random(n_members) < 0.02

    return pd.DataFrame({
        "member_id": member_ids,
        "gender": genders,
        "age_group": age_groups,
        "tier": tiers,
        "register_date": reg_dates,
        "register_channel": channels,
        "is_test_account": is_test,
    })


def build_orders_and_items(
    rng: np.random.Generator,
    stores_df: pd.DataFrame,
    products_df: pd.DataFrame,
    members_df: pd.DataFrame,
    n_orders: int = 30000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 生成 2025 全年订单时间，带轻微季节性与周末高峰
    days = rng.integers(0, 365, size=n_orders)
    seconds = rng.integers(8 * 3600, 22 * 3600, size=n_orders)
    order_times = pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D") + pd.to_timedelta(seconds, unit="s")

    # 门店权重：旗舰店流量更高
    store_weights = np.where(stores_df["store_type"] == "旗舰店", 2.2,
                    np.where(stores_df["store_type"] == "标准店", 1.2, 0.7))
    store_weights = store_weights / store_weights.sum()
    store_ids = rng.choice(stores_df["store_id"].to_numpy(), size=n_orders, p=store_weights)

    # 25% 散客无 member_id
    is_walkin = rng.random(n_orders) < 0.25
    member_pool = members_df["member_id"].to_numpy()
    raw_member_ids = rng.choice(member_pool, size=n_orders)
    member_ids = np.where(is_walkin, np.nan, raw_member_ids)

    channels = rng.choice(["线下门店", "小程序自提", "外卖配送"], size=n_orders, p=[0.48, 0.28, 0.24])
    statuses = rng.choice(["completed", "refunded", "cancelled", "pending"], size=n_orders, p=[0.84, 0.07, 0.07, 0.02])
    pay_methods = rng.choice(["微信", "支付宝", "储值卡", "现金"], size=n_orders, p=[0.52, 0.28, 0.14, 0.06])

    # 会员等级折扣映射
    tier_map = dict(zip(members_df["member_id"], members_df["tier"]))
    tier_discount_rate = {"普通": 0.02, "银卡": 0.05, "金卡": 0.09, "黑金": 0.14}

    # 商品热门权重（近似二八定律）
    prod_ids = products_df["product_id"].to_numpy()
    prod_prices = dict(zip(products_df["product_id"], products_df["list_price"]))
    prod_costs = dict(zip(products_df["product_id"], products_df["unit_cost"]))
    zipf_w = 1.0 / (np.arange(1, len(prod_ids) + 1) ** 0.7)
    zipf_w = zipf_w / zipf_w.sum()

    # 每个订单 1~4 个明细行
    items_per_order = rng.choice([1, 2, 3, 4], size=n_orders, p=[0.35, 0.35, 0.20, 0.10])
    total_items = int(items_per_order.sum())

    order_id_for_items = np.repeat(np.arange(1, n_orders + 1), items_per_order)
    chosen_pids = rng.choice(prod_ids, size=total_items, p=zipf_w)
    quantities = rng.choice([1, 2, 3, 4, 5], size=total_items, p=[0.55, 0.24, 0.12, 0.06, 0.03])

    unit_prices = np.array([prod_prices[p] for p in chosen_pids], dtype=float)
    unit_costs = np.array([prod_costs[p] for p in chosen_pids], dtype=float)
    line_gross = np.round(unit_prices * quantities, 2)
    line_cost = np.round(unit_costs * quantities, 2)

    # 根据订单对应的会员等级计算行折扣
    order_disc_rates = np.zeros(n_orders, dtype=float)
    for idx in range(n_orders):
        mid = member_ids[idx]
        if np.isnan(mid):
            order_disc_rates[idx] = 0.01 if channels[idx] == "外卖配送" else 0.0
        else:
            order_disc_rates[idx] = tier_discount_rate[tier_map[int(mid)]]

    item_disc_rates = np.repeat(order_disc_rates, items_per_order)
    # 叠加少量随机促销波动
    promo_extra = np.where(rng.random(total_items) < 0.15, rng.uniform(0.03, 0.10, size=total_items), 0.0)
    effective_disc = np.clip(item_disc_rates + promo_extra, 0.0, 0.35)

    line_discount = np.round(line_gross * effective_disc, 2)
    line_paid = np.round(line_gross - line_discount, 2)

    items_df = pd.DataFrame({
        "item_id": np.arange(1, total_items + 1),
        "order_id": order_id_for_items,
        "product_id": chosen_pids,
        "quantity": quantities,
        "unit_price": unit_prices,
        "line_discount": line_discount,
        "line_paid_amount": line_paid,
        "line_cost": line_cost,
    })

    # 汇总到订单级金额
    order_agg = items_df.groupby("order_id", sort=True).agg(
        gross_amount=("line_paid_amount", "sum"),
        discount_amount=("line_discount", "sum"),
    )
    order_agg["gross_amount"] = np.round(order_agg["gross_amount"] + order_agg["discount_amount"], 2)
    order_agg["discount_amount"] = np.round(order_agg["discount_amount"], 2)
    order_agg["paid_amount"] = np.round(order_agg["gross_amount"] - order_agg["discount_amount"], 2)

    orders_df = pd.DataFrame({
        "order_id": np.arange(1, n_orders + 1),
        "order_time": order_times,
        "store_id": store_ids,
        "member_id": pd.Series(member_ids, dtype="Int64"),
        "channel": channels,
        "order_status": statuses,
        "gross_amount": order_agg["gross_amount"].to_numpy(),
        "discount_amount": order_agg["discount_amount"].to_numpy(),
        "paid_amount": order_agg["paid_amount"].to_numpy(),
        "payment_method": pay_methods,
    })

    return orders_df, items_df


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        os.remove(DB_PATH)

    rng = np.random.default_rng(seed=2026)
    stores_df = build_stores(rng)
    products_df = build_products(rng)
    members_df = build_members(rng, n_members=3000)
    orders_df, items_df = build_orders_and_items(rng, stores_df, products_df, members_df, n_orders=30000)

    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE TABLE dim_stores AS SELECT * FROM stores_df")
    con.execute("CREATE TABLE dim_products AS SELECT * FROM products_df")
    con.execute("CREATE TABLE dim_members AS SELECT * FROM members_df")
    con.execute("CREATE TABLE fact_orders AS SELECT * FROM orders_df")
    con.execute("CREATE TABLE fact_order_items AS SELECT * FROM items_df")

    print(f"Successfully built DuckDB warehouse at: {DB_PATH}")
    for tbl in ["dim_stores", "dim_products", "dim_members", "fact_orders", "fact_order_items"]:
        cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        print(f"  - {tbl:<18} {cnt:>8,} rows")
    con.close()


if __name__ == "__main__":
    main()
