"""Feature engineering at three levels: order, customer (RFM) and country.

The supervised task predicts whether an *order* (invoice) was placed from outside the
UK using only information about the basket itself. Identifiers (TransactionNo,
CustomerNo) are deliberately NOT features - every customer and every order maps to
exactly one country, so an ID is a lookup key for the answer (target leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Keyword groups for product names -> share of an order's lines that match each group.
KEYWORD_GROUPS: dict[str, str] = {
    "kw_christmas": r"christmas|xmas|santa|reindeer|advent|snowman|snowflake|noel|stocking|tinsel",
    "kw_bags": r"\bbags?\b|shopper|tote|\bpurse\b",
    "kw_lights_candles": r"candle|t-light|tlight|lantern|\blamp\b|light holder|fairy light",
    "kw_kitchen": r"\bmug\b|\bcup\b|teapot|\bplate\b|\bbowl\b|\bcake\b|baking|\bjar\b|\btin\b|kitchen|spoon|cutlery|apron",
    "kw_storage_home": r"\bbox\b|storage|basket|crate|\bhook|cabinet|shelf|frame|cushion|\bclock\b",
    "kw_party_paper": r"\bcards?\b|wrap|ribbon|party|balloon|\bgift|paper|napkin|bunting|banner",
    "kw_garden": r"garden|\bbird|flower|\bplant|\bpot\b|watering|outdoor|\bsign\b",
    "kw_kids_toys": r"\btoy|\bdoll|children|\bkids?\b|\bchild|\bgame\b|puzzle|spaceboy|dolly",
    "kw_vintage": r"vintage|retro|antique|victorian|\bshabby",
    "kw_jewellery": r"necklace|bracelet|earring|\bring\b|\bbead",
}

ORDER_NUMERIC_FEATURES = [
    "n_lines", "n_unique_products", "total_qty", "total_value",
    "mean_price", "median_price", "max_price", "min_price", "std_price",
    "mean_rel_price", "min_rel_price", "max_rel_price",
    "mean_qty", "median_qty", "max_qty", "std_qty",
    "mean_line_value", "max_line_value",
    "share_bulk_lines", "share_pack_qty", "share_single_qty",
    "dow", "dom", "month", "is_weekend",
] + list(KEYWORD_GROUPS)
ORDER_TEXT_FEATURE = "products_text"   # product *names* joined per order
ORDER_CODES_FEATURE = "product_codes"  # product *codes* joined per order (item-level bag of products)
ORDER_META_COLUMNS = ["TransactionNo", "CustomerNo", "Country", "Date", "IsROW"]


def build_order_table(clean: pd.DataFrame) -> pd.DataFrame:
    """One row per order (invoice) with basket-level features. No identifiers as features."""
    df = clean.copy()
    names = df["ProductName"].fillna("").str.lower()
    for col, pattern in KEYWORD_GROUPS.items():
        df[col] = names.str.contains(pattern, regex=True).astype("float32")
    df["is_bulk"] = (df["Quantity"] >= 12).astype("float32")
    df["is_pack"] = ((df["Quantity"] % 6 == 0) & (df["Quantity"] >= 6)).astype("float32")
    df["is_single"] = (df["Quantity"] == 1).astype("float32")

    # Price relative to the same product's typical price in the same month. Absolute prices drift
    # strongly over the year (Nov-Dec 2019 are far lower), so a drift-robust version is added.
    ym = df["Date"].dt.to_period("M")
    med_pm = df.groupby(["ProductNo", ym])["Price"].transform("median")
    cnt_pm = df.groupby(["ProductNo", ym])["Price"].transform("size")
    med_p = df.groupby("ProductNo")["Price"].transform("median")
    df["rel_price"] = df["Price"] / np.where(cnt_pm >= 3, med_pm, med_p)

    grp = df.groupby("TransactionNo", sort=False)
    orders = grp.agg(
        CustomerNo=("CustomerNo", "first"),
        Country=("Country", "first"),
        Date=("Date", "first"),
        IsROW=("IsROW", "first"),
        n_lines=("ProductNo", "size"),
        n_unique_products=("ProductNo", "nunique"),
        total_qty=("Quantity", "sum"),
        total_value=("LineValue", "sum"),
        mean_price=("Price", "mean"),
        median_price=("Price", "median"),
        max_price=("Price", "max"),
        min_price=("Price", "min"),
        std_price=("Price", "std"),
        mean_rel_price=("rel_price", "mean"),
        min_rel_price=("rel_price", "min"),
        max_rel_price=("rel_price", "max"),
        mean_qty=("Quantity", "mean"),
        median_qty=("Quantity", "median"),
        max_qty=("Quantity", "max"),
        std_qty=("Quantity", "std"),
        mean_line_value=("LineValue", "mean"),
        max_line_value=("LineValue", "max"),
        share_bulk_lines=("is_bulk", "mean"),
        share_pack_qty=("is_pack", "mean"),
        share_single_qty=("is_single", "mean"),
        **{k: (k, "mean") for k in KEYWORD_GROUPS},
        **{ORDER_TEXT_FEATURE: ("ProductName", lambda s: " | ".join(s.dropna().str.lower()))},
        **{ORDER_CODES_FEATURE: ("ProductNo", lambda s: " ".join(s.astype(str)))},
    )
    orders[["std_price", "std_qty"]] = orders[["std_price", "std_qty"]].fillna(0.0)
    orders["dow"] = orders["Date"].dt.dayofweek
    orders["dom"] = orders["Date"].dt.day
    orders["month"] = orders["Date"].dt.month
    orders["is_weekend"] = (orders["dow"] >= 5).astype(int)
    orders = orders.reset_index()
    return orders


def build_rfm(clean: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Customer-level RFM(+) table. Snapshot defaults to the day after the last order."""
    if snapshot is None:
        snapshot = clean["Date"].max() + pd.Timedelta(days=1)
    g = clean.groupby("CustomerNo")
    rfm = pd.DataFrame(
        {
            "Country": g["Country"].first(),
            "IsROW": g["IsROW"].first(),
            "recency_days": (snapshot - g["Date"].max()).dt.days,
            "frequency": g["TransactionNo"].nunique(),
            "monetary": g["LineValue"].sum(),
            "n_products": g["ProductNo"].nunique(),
            "tenure_days": (g["Date"].max() - g["Date"].min()).dt.days,
        }
    )
    rfm["avg_order_value"] = rfm["monetary"] / rfm["frequency"]
    return rfm


def build_country_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Country-level behavioural profile used to segment *markets* (countries)."""
    df = clean.copy()
    xmas = df["ProductName"].fillna("").str.lower().str.contains(KEYWORD_GROUPS["kw_christmas"], regex=True)
    df["is_xmas"] = xmas.astype(float)
    df["xmas_value"] = df["LineValue"] * df["is_xmas"]
    df["is_bulk"] = (df["Quantity"] >= 12).astype(float)
    g = df.groupby("Country")
    orders_per_country = g["TransactionNo"].nunique()
    t = pd.DataFrame(
        {
            "revenue": g["LineValue"].sum(),
            "n_orders": orders_per_country,
            "n_customers": g["CustomerNo"].nunique(),
            "n_lines": g.size(),
            "units": g["Quantity"].sum(),
            "n_products": g["ProductNo"].nunique(),
            "xmas_value": g["xmas_value"].sum(),
            "bulk_share": g["is_bulk"].mean(),
        }
    )
    t["aov"] = t["revenue"] / t["n_orders"]
    t["units_per_order"] = t["units"] / t["n_orders"]
    t["lines_per_order"] = t["n_lines"] / t["n_orders"]
    t["avg_unit_price"] = t["revenue"] / t["units"]
    t["revenue_per_customer"] = t["revenue"] / t["n_customers"]
    t["orders_per_customer"] = t["n_orders"] / t["n_customers"]
    t["xmas_share"] = t["xmas_value"] / t["revenue"]
    t["revenue_share"] = t["revenue"] / t["revenue"].sum()
    return t.drop(columns=["xmas_value"]).sort_values("revenue", ascending=False)
