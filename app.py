from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import hashlib
import html


st.set_page_config(
    page_title="Commerce Profitability | Management Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
:root { --ink:#14252a; --muted:#62777a; --teal:#147d73; --mint:#e8f3ef; --line:#dbe6e2; --paper:#f7faf8; }
html, body, [class*="css"] { font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif; color:var(--ink); }
.stApp { background:var(--paper); }
[data-testid="stHeader"] { background:rgba(247,250,248,.92); }
[data-testid="stSidebar"] { background:#f0f5f2; border-right:1px solid var(--line); }
h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; }
h1 { font-size:2.3rem !important; }
.hero { padding:1.2rem 0 .55rem; }
.eyebrow { color:var(--teal); font-size:.72rem; letter-spacing:.16em; font-weight:700; text-transform:uppercase; }
.subtle { color:var(--muted); }
div[data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:14px; padding:16px 18px; }
div[data-testid="stMetricLabel"] { color:var(--muted); font-size:.84rem; }
div[data-testid="stMetricValue"] { font-family:'Manrope',sans-serif; letter-spacing:-.04em; }
div[data-testid="stTabs"] button { font-weight:600; }
.insight { background:white; border:1px solid var(--line); border-left:4px solid var(--teal); border-radius:10px; padding:13px 16px; margin:.5rem 0; }
.footnote { color:var(--muted); font-size:.82rem; }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


class DataValidationError(ValueError):
    """Raised when an uploaded CSV cannot support the requested analysis."""


ALIASES: dict[str, tuple[str, ...]] = {
    "net_sales": ("netsalesinr", "netsales", "netsalesafterdiscount", "revenue", "salesafterdiscount", "sales"),
    "gross_sales": ("grosssalesinr", "grosssales", "grossrevenue", "listrevenue"),
    "discount_pct": ("discountpct", "discountpercent", "discountpercentage", "discount"),
    "units": ("units", "quantity", "qty", "itemquantity"),
    "unit_cost": ("unitcostinr", "unitcost", "costperunit", "unitproductcost"),
    "product_cost": ("totalproductcost", "productcost", "cogs", "costofgoodssold", "merchandisecost"),
    "delivery_cost": ("deliverycostinr", "deliverycost", "shippingcost", "fulfillmentcost"),
    "handling_cost": ("returnhandlingcostinr", "returnhandlingcost", "handlingcost", "returncost"),
    "returned": ("returned", "isreturned", "returnflag", "wasreturned"),
    "order_id": ("orderid", "transactionid", "invoiceid", "id"),
    "order_date": ("orderdate", "date", "transactiondate", "purchasedate"),
    "rating": ("customerrating", "rating", "satisfactionrating", "satisfaction"),
    "promised_hours": ("promiseddeliveryhours", "promiseddeliverytime", "promisedhours"),
    "actual_hours": ("actualdeliveryhours", "actualdeliverytime", "deliveryhours"),
    "distance": ("deliverydistancekm", "deliverydistance", "distancekm"),
    "category": ("category", "productcategory"),
    "product": ("product", "productname", "sku", "item"),
    "city": ("city", "location", "destinationcity"),
    "channel": ("saleschannel", "channel", "platform"),
    "campaign": ("campaign", "promotion", "promotionname"),
    "return_reason": ("returnreason", "reasonforreturn"),
}

DIMENSIONS = {
    "category": "Category",
    "product": "Product",
    "campaign": "Campaign",
    "city": "City",
    "channel": "Sales channel",
}


def _key(value: Any) -> str:
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())


def _resolve(columns: list[str], field: str) -> str | None:
    by_key = {_key(column): column for column in columns}
    for alias in ALIASES[field]:
        if alias in by_key:
            return by_key[alias]
    return None


def _numeric(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    text = text.str.replace(r"[₹$€£,\s]", "", regex=True)
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    text = text.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    return pd.to_numeric(text, errors="coerce")


def _flag(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.lower()
    yes = {"yes", "y", "true", "1", "returned", "return"}
    no = {"no", "n", "false", "0", "not returned", ""}
    unknown = ~normalized.isin(yes | no) & normalized.notna()
    if unknown.any():
        raise DataValidationError(
            "The return indicator contains values that could not be interpreted. "
            "Use Yes/No, True/False, or 1/0."
        )
    return normalized.isin(yes)


@dataclass
class PreparedData:
    data: pd.DataFrame
    notes: list[str]
    source_columns: dict[str, str | None]
    input_rows: int


def prepare_data(raw: pd.DataFrame) -> PreparedData:
    if raw.empty:
        raise DataValidationError("This CSV has headers but no data rows.")

    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    if any(not c for c in raw.columns):
        raise DataValidationError("Every column needs a name. Rename blank CSV headers and upload again.")
    if len({_key(c) for c in raw.columns}) != len(raw.columns):
        raise DataValidationError("Two or more column names become identical after punctuation and spaces are removed. Rename them so each column is unique.")

    source = {field: _resolve(list(raw.columns), field) for field in ALIASES}
    sales_col = source["net_sales"] or source["gross_sales"]
    product_cost_col = source["product_cost"]
    if product_cost_col is None and source["unit_cost"] is not None and source["units"] is not None:
        product_cost_col = source["unit_cost"]
    missing = []
    if sales_col is None:
        missing.append("a sales amount (for example Net_Sales or Revenue)")
    if product_cost_col is None:
        missing.append("product cost (a total product-cost field, or unit cost plus units)")
    if missing:
        raise DataValidationError(
            "This CSV is not yet compatible: it needs " + " and ".join(missing) + ". "
            "Delivery and return-handling costs are optional and default to zero when absent."
        )

    notes: list[str] = []
    n = len(raw)
    out = pd.DataFrame(index=raw.index)

    def numeric_field(field: str, column: str | None, default: float | None = None, required: bool = False) -> pd.Series:
        if column is None:
            if default is not None:
                return pd.Series(default, index=raw.index, dtype="float64")
            return pd.Series(np.nan, index=raw.index, dtype="float64")
        original = raw[column]
        values = _numeric(original).astype("float64")
        invalid = original.notna() & original.astype("string").str.strip().ne("") & values.isna()
        if invalid.any():
            notes.append(f"{int(invalid.sum()):,} value(s) in {column} could not be read as numbers.")
        if required and values.isna().any():
            raise DataValidationError(
                f"{column} has {int(values.isna().sum()):,} blank or invalid value(s). Correct those values and upload again; required financial rows are not silently dropped."
            )
        return values

    net_col = source["net_sales"]
    gross_col = source["gross_sales"]
    discount_col = source["discount_pct"]
    discount = numeric_field("discount", discount_col, default=0.0)
    invalid_discount = discount.notna() & ~discount.between(0, 100)
    if invalid_discount.any():
        notes.append(f"{int(invalid_discount.sum()):,} discount value(s) were outside 0–100% and treated as zero for scenario calculations.")
    discount = discount.where(discount.between(0, 100), 0.0).fillna(0.0)

    if net_col is not None:
        net_sales = numeric_field("net sales", net_col, required=True)
    else:
        gross_for_net = numeric_field("gross sales", gross_col, required=True)
        net_sales = gross_for_net * (1 - discount / 100)
        notes.append("Net sales were estimated from gross sales and discount percentage because a net-sales column was not supplied.")

    if gross_col is not None:
        gross_sales = numeric_field("gross sales", gross_col, required=True)
    elif discount_col is not None:
        remaining_fraction = 1 - discount / 100
        gross_sales = (net_sales / remaining_fraction.where(remaining_fraction > 0)).fillna(net_sales)
        notes.append("Gross sales were estimated from net sales and discount percentage.")
    else:
        gross_sales = net_sales.copy()
        notes.append("Gross sales were not supplied; net sales are used as the discount-recovery baseline.")

    out["net_sales"] = net_sales
    out["gross_sales"] = gross_sales
    out["discount_pct"] = discount

    if source["product_cost"] is not None and source["product_cost"] != source["unit_cost"]:
        product_cost = numeric_field("product cost", source["product_cost"], required=True)
    else:
        unit_cost = numeric_field("unit cost", source["unit_cost"], required=True)
        units = numeric_field("units", source["units"], default=1.0, required=source["units"] is not None)
        if source["units"] is None:
            notes.append("Units were not supplied; each row is treated as one unit for unit-cost calculations.")
        product_cost = unit_cost * units
    out["product_cost"] = product_cost

    out["delivery_cost"] = numeric_field("delivery cost", source["delivery_cost"], default=0.0).fillna(0.0)
    out["handling_cost"] = numeric_field("handling cost", source["handling_cost"], default=0.0).fillna(0.0)
    if source["delivery_cost"] is None:
        notes.append("Delivery cost was not supplied and is treated as zero.")
    if source["handling_cost"] is None:
        notes.append("Return-handling cost was not supplied and is treated as zero.")

    if source["returned"] is not None:
        returned = _flag(raw[source["returned"]].fillna("No"))
    else:
        returned = pd.Series(False, index=raw.index)
        notes.append("No return indicator was supplied; all rows are treated as non-returns.")
    out["returned"] = returned
    out["recognized_revenue"] = out["net_sales"].where(~returned, 0.0)
    out["contribution"] = (
        out["recognized_revenue"]
        - out["product_cost"]
        - out["delivery_cost"]
        - out["handling_cost"].where(returned, 0.0)
    )

    out["order_id"] = raw[source["order_id"]].astype("string").str.strip() if source["order_id"] else pd.Series(raw.index.astype(str), index=raw.index)
    if source["order_id"]:
        duplicates = int(out["order_id"].duplicated(keep=False).sum())
        if duplicates:
            notes.append(f"{duplicates:,} rows share an order ID. Results use rows as transactions; they are not deduplicated.")

    if source["order_date"]:
        out["date"] = pd.to_datetime(raw[source["order_date"]], errors="coerce")
        invalid_dates = int(out["date"].isna().sum())
        if invalid_dates:
            notes.append(f"{invalid_dates:,} date value(s) could not be interpreted and are omitted from time-based charts.")
    else:
        out["date"] = pd.NaT

    if source["rating"]:
        rating = numeric_field("rating", source["rating"])
        invalid_rating = rating.notna() & ~rating.between(0, 5)
        if invalid_rating.any():
            notes.append(f"{int(invalid_rating.sum()):,} rating value(s) outside the 0–5 scale are excluded from the average.")
        out["rating"] = rating.where(rating.between(0, 5))
    else:
        out["rating"] = np.nan

    for field in ("promised_hours", "actual_hours", "distance"):
        out[field] = numeric_field(field, source[field]) if source[field] else np.nan
    out["late"] = (out["actual_hours"] > out["promised_hours"]) if source["actual_hours"] and source["promised_hours"] else False

    for field in DIMENSIONS:
        col = source[field]
        if col:
            values = raw[col].astype("string").str.strip().replace("", pd.NA).fillna("Unknown")
            out[field] = values.astype(str)
        else:
            out[field] = "All orders"
    out["return_reason"] = (
        raw[source["return_reason"]].astype("string").str.strip().replace("", pd.NA).fillna("Unspecified").astype(str)
        if source["return_reason"] else "Unspecified"
    )
    out.reset_index(drop=True, inplace=True)

    reported_col = {_key(c): c for c in raw.columns}.get("contributionprofitinr") or {_key(c): c for c in raw.columns}.get("contributionprofit")
    if reported_col:
        reported = _numeric(raw[reported_col]).astype("float64")
        comparable = reported.notna()
        if comparable.any():
            diffs = (reported[comparable].reset_index(drop=True) - out.loc[comparable.to_numpy(), "contribution"]).abs()
            mismatch = int((diffs > 0.02).sum())
            if mismatch:
                notes.append(f"Reported contribution profit differs from the component-based reconciliation by more than ₹0.02 on {mismatch:,} row(s); the dashboard uses the recalculated amount.")

    if (out[["net_sales", "gross_sales", "product_cost", "delivery_cost", "handling_cost"]].to_numpy() < 0).any():
        notes.append("Negative financial values were found. They are retained as provided; scenario improvements may not be monotonic for credit or adjustment rows.")
    return PreparedData(out, list(dict.fromkeys(notes)), source, n)


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    revenue = float(frame["recognized_revenue"].sum())
    profit = float(frame["contribution"].sum())
    count = int(len(frame))
    returns = int(frame["returned"].sum())
    return {
        "orders": count,
        "gross_sales": float(frame["gross_sales"].sum()),
        "net_sales": float(frame["net_sales"].sum()),
        "revenue": revenue,
        "profit": profit,
        "margin": profit / revenue if revenue else np.nan,
        "return_rate": returns / count if count else np.nan,
        "rating": float(frame["rating"].mean()) if frame["rating"].notna().any() else np.nan,
        "on_time_rate": float((~frame["late"]).mean()) if frame["promised_hours"].notna().any() and frame["actual_hours"].notna().any() else np.nan,
        "avg_delay": float((frame["actual_hours"] - frame["promised_hours"]).mean()) if frame["promised_hours"].notna().any() and frame["actual_hours"].notna().any() else np.nan,
    }


def scenario_result(
    frame: pd.DataFrame,
    price_pct: float = 0,
    discount_reduction_pp: float = 0,
    delivery_saving_pct: float = 0,
    return_prevention_pct: float = 0,
) -> dict[str, float]:
    """Scenario math: volume, costs, and return incidence stay fixed except for the explicit controls."""
    components = _scenario_components(frame, discount_reduction_pp)
    calculated = _scenario_from_components(components, price_pct, discount_reduction_pp, delivery_saving_pct, return_prevention_pct)
    base = summarize(frame)
    return {
        "revenue": calculated["revenue"],
        "profit": calculated["profit"],
        "margin": calculated["margin"],
        "profit_delta": calculated["profit"] - base["profit"],
        "revenue_delta": calculated["revenue"] - base["revenue"],
    }


def _scenario_components(frame: pd.DataFrame, discount_reduction_pp: float = 0.0) -> dict[str, float]:
    returned = frame["returned"].to_numpy(dtype=bool)
    discount_value = np.minimum(frame["discount_pct"].to_numpy(), max(0.0, discount_reduction_pp))
    recovery = frame["gross_sales"].to_numpy() * discount_value / 100
    return {
        "nonreturn_sales": float(frame.loc[~frame["returned"], "net_sales"].sum()),
        "return_sales": float(frame.loc[frame["returned"], "net_sales"].sum()),
        "discount_nonreturn_at_level": float(recovery[~returned].sum()),
        "discount_return_at_level": float(recovery[returned].sum()),
        "product_cost": float(frame["product_cost"].sum()),
        "delivery_cost": float(frame["delivery_cost"].sum()),
        "return_handling": float(frame.loc[frame["returned"], "handling_cost"].sum()),
    }


def _scenario_from_components(
    c: dict[str, float], price_pct: float, discount_reduction_pp: float,
    delivery_saving_pct: float, return_prevention_pct: float,
) -> dict[str, float]:
    """O(1) scenario evaluation from data aggregates; used by the goal-search grid."""
    prevented = float(np.clip(return_prevention_pct / 100, 0, 1))
    nonreturn_sales = c["nonreturn_sales"] + prevented * c["return_sales"]
    retained = (nonreturn_sales + c.get("discount_nonreturn_at_level", 0.0) + prevented * c.get("discount_return_at_level", 0.0))
    revenue = retained * (1 + max(0, price_pct) / 100)
    delivery = c["delivery_cost"] * (1 - float(np.clip(delivery_saving_pct / 100, 0, 1)))
    handling = c["return_handling"] * (1 - prevented)
    profit = revenue - c["product_cost"] - delivery - handling
    return {"revenue": revenue, "profit": profit, "margin": profit / revenue if revenue else np.nan}


def max_controls(frame: pd.DataFrame) -> dict[str, float]:
    max_discount = float(min(30, frame["discount_pct"].clip(lower=0, upper=100).max())) if len(frame) else 0.0
    return {
        "price": 10.0,
        "discount": max_discount,
        "delivery": 50.0 if frame["delivery_cost"].sum() > 0 else 0.0,
        "returns": 100.0 if frame["returned"].any() else 0.0,
    }


def goal_search(frame: pd.DataFrame, target: float, target_kind: str) -> dict[str, Any]:
    """Search 11 levels per control; return the least normalized intervention effort found."""
    caps = max_controls(frame)
    options = {
        name: np.linspace(0, cap, 11) if cap else np.array([0.0])
        for name, cap in caps.items()
    }
    candidates: list[dict[str, float]] = []
    best_value = -np.inf
    components = _scenario_components(frame)
    # Store per-row discount recovery arrays transiently so each goal-grid evaluation
    # uses vectorized NumPy and never recalculates transaction aggregates.
    is_returned = frame["returned"].to_numpy(dtype=bool)
    gross = frame["gross_sales"].to_numpy()
    discounts = frame["discount_pct"].to_numpy()

    def evaluate(p: float, d: float, s: float, r: float) -> dict[str, float]:
        level = np.minimum(discounts, max(0.0, d)) / 100
        recovery = gross * level
        components["discount_nonreturn_at_level"] = float(recovery[~is_returned].sum())
        components["discount_return_at_level"] = float(recovery[is_returned].sum())
        return _scenario_from_components(components, p, d, s, r)

    best_at_caps = evaluate(caps["price"], caps["discount"], caps["delivery"], caps["returns"])
    for p in options["price"]:
        for d in options["discount"]:
            for s in options["delivery"]:
                for r in options["returns"]:
                    result = evaluate(float(p), float(d), float(s), float(r))
                    value = result["profit"] if target_kind == "profit" else result["margin"]
                    if np.isfinite(value):
                        best_value = max(best_value, value)
                        meets = value >= target if target_kind == "profit" else value >= target / 100
                        if meets:
                            effort = sum(
                                (v / caps[k]) if caps[k] else 0.0
                                for k, v in (("price", p), ("discount", d), ("delivery", s), ("returns", r))
                            )
                            candidates.append({
                                "price": float(p), "discount": float(d), "delivery": float(s), "returns": float(r),
                                "effort": float(effort), "profit": result["profit"], "margin": result["margin"] * 100,
                            })
    candidates.sort(key=lambda row: (row["effort"], row["profit"]))
    has_negative = (frame[["net_sales", "gross_sales", "product_cost", "delivery_cost", "handling_cost"]].to_numpy() < 0).any()
    max_profit = best_at_caps["profit"]
    proof = target_kind == "profit" and not has_negative and target > max_profit + 1e-8
    return {
        "solutions": candidates,
        "best_at_caps": best_at_caps,
        "max_grid_value": best_value,
        "proven_unattainable": bool(proof),
        "caps": caps,
        "search_levels": 11,
    }


def _money(value: float, compact: bool = False) -> str:
    if not np.isfinite(value):
        return "—"
    if compact and abs(value) >= 1_000_000:
        return f"₹{value / 1_000_000:,.2f}M"
    if compact and abs(value) >= 100_000:
        return f"₹{value / 100_000:,.2f}L"
    return f"₹{value:,.0f}"


def _margin(value: float) -> str:
    return f"{value:.1%}" if np.isfinite(value) else "—"


def _insights(frame: pd.DataFrame, totals: dict[str, float]) -> list[str]:
    insights: list[str] = []
    if totals["orders"] == 0:
        return ["No transactions remain after applying these filters."]
    insights.append(
        f"The selected transactions generated {_money(totals['revenue'], True)} in retained revenue and "
        f"{_money(totals['profit'], True)} in contribution profit, a {_margin(totals['margin'])} contribution margin."
    )
    if frame["returned"].any():
        returned = frame[frame["returned"]]
        return_cost = float(returned["handling_cost"].sum())
        revenue_at_risk = float(returned["net_sales"].sum())
        insights.append(
            f"{totals['return_rate']:.1%} of transaction rows are marked returned. Those rows account for "
            f"{_money(revenue_at_risk, True)} of net sales that were reversed and {_money(return_cost, True)} in return-handling cost."
        )
    for field, label in DIMENSIONS.items():
        if field not in frame or frame[field].nunique() < 2:
            continue
        grouped = frame.groupby(field, dropna=False).agg(
            orders=("contribution", "size"), revenue=("recognized_revenue", "sum"), profit=("contribution", "sum"),
            returns=("returned", "mean"),
        )
        eligible = grouped[grouped["orders"] >= max(5, int(len(frame) * 0.005))].copy()
        if eligible.empty:
            continue
        eligible["margin"] = eligible["profit"] / eligible["revenue"].replace(0, np.nan)
        worst = eligible.sort_values("profit").iloc[0]
        best = eligible.sort_values("profit", ascending=False).iloc[0]
        if worst["profit"] < 0:
            insights.append(
                f"Within {label.lower()}, “{eligible.sort_values('profit').index[0]}” has the lowest contribution ({_money(worst['profit'], True)} across {int(worst['orders']):,} rows). This is an investigation priority, not evidence that the segment caused the result."
            )
        if best["profit"] > 0 and (best["profit"] - worst["profit"]) > max(1.0, abs(totals["profit"]) * 0.05):
            insights.append(
                f"“{eligible.sort_values('profit', ascending=False).index[0]}” contributes the most profit in {label.lower()} ({_money(best['profit'], True)}); compare its cost, discount, return, and service profile with weaker segments."
            )
        break
    if np.isfinite(totals["on_time_rate"]):
        insights.append(
            f"On-time delivery is {totals['on_time_rate']:.1%} of rows with usable promised and actual times; the average delivery variance is {totals['avg_delay']:+.1f} hours (positive means late)."
        )
    if np.isfinite(totals["rating"]):
        rating_coverage = frame["rating"].notna().mean()
        insights.append(f"Average valid customer rating is {totals['rating']:.2f}/5, available for {rating_coverage:.1%} of selected rows.")
    return insights[:6]


def _segment_table(frame: pd.DataFrame, field: str) -> pd.DataFrame:
    data = frame.groupby(field, dropna=False).agg(
        Orders=("contribution", "size"),
        Revenue=("recognized_revenue", "sum"),
        Contribution=("contribution", "sum"),
        Returns=("returned", "mean"),
        Avg_Rating=("rating", "mean"),
    ).reset_index()
    data["Margin"] = data["Contribution"] / data["Revenue"].replace(0, np.nan)
    return data


def _filter_data(frame: pd.DataFrame) -> pd.DataFrame:
    filtered = frame
    with st.sidebar:
        st.markdown("### Explore the data")
        st.caption("Filters affect all historical metrics, charts, insights, and scenarios.")
        for field, label in DIMENSIONS.items():
            values = sorted(filtered[field].dropna().astype(str).unique().tolist()) if field in filtered else []
            if values and len(values) > 1:
                picked = st.multiselect(label, values, default=values, key=f"filter_{field}")
                filtered = filtered[filtered[field].astype(str).isin(picked)]
        valid_dates = filtered["date"].dropna()
        if not valid_dates.empty:
            date_min, date_max = valid_dates.min().date(), valid_dates.max().date()
            chosen = st.date_input("Order date", value=(date_min, date_max), min_value=date_min, max_value=date_max)
            if isinstance(chosen, tuple) and len(chosen) == 2:
                filtered = filtered[filtered["date"].isna() | filtered["date"].dt.date.between(chosen[0], chosen[1])]
    return filtered


def _render_financial_definition() -> None:
    with st.expander("How the financial measures are calculated", expanded=False):
        st.markdown(
            "- **Net sales** are after discounts. If the CSV provides gross sales and a discount rate instead, net sales are estimated from those fields.\n"
            "- **Retained revenue** is net sales for non-returned rows; sales are reversed for rows marked returned.\n"
            "- **Contribution profit** = retained revenue − product cost − delivery cost − return-handling cost on returned rows. Product and delivery costs remain on returned orders. This matches the supplied dataset’s contribution field when the component fields are available.\n"
            "- **Contribution margin** = contribution profit ÷ retained revenue. It is undefined when retained revenue is zero.\n"
            "- Discounts are already reflected in net sales and are not subtracted again. Any cost category not present in the CSV is treated as zero and called out below. These are contribution measures; overhead, taxes, and financing costs are not inferred."
        )


def _render_dashboard(frame: pd.DataFrame, prepared: PreparedData) -> None:
    totals = summarize(frame)
    st.markdown('<div class="hero"><div class="eyebrow">Management decision support</div><h1>Commerce Profitability Studio</h1><div class="subtle">A data-led view of contribution, service, and practical operating choices.</div></div>', unsafe_allow_html=True)
    st.caption(f"Analyzing {len(frame):,} of {prepared.input_rows:,} uploaded transaction rows · Results are historical unless marked scenario.")
    _render_financial_definition()

    if frame.empty:
        st.warning("No rows match the selected filters. Adjust a filter in the sidebar to continue.")
        return

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Transactions", f"{totals['orders']:,.0f}")
    k2.metric("Retained revenue", _money(totals["revenue"], True), help="Net sales after discounts, with returned sales reversed.")
    k3.metric("Contribution profit", _money(totals["profit"], True))
    k4.metric("Contribution margin", _margin(totals["margin"]))
    k5.metric("Return rate", f"{totals['return_rate']:.1%}")
    if np.isfinite(totals["rating"]):
        k6.metric("Customer rating", f"{totals['rating']:.2f}/5")
    elif np.isfinite(totals["on_time_rate"]):
        k6.metric("On-time delivery", f"{totals['on_time_rate']:.1%}")
    else:
        k6.metric("Average rating", "Not supplied")
    if np.isfinite(totals["on_time_rate"]):
        st.caption(f"Delivery performance: {totals['on_time_rate']:.1%} on time · average variance {totals['avg_delay']:+.1f} hours; calculated only where both promised and actual times are available.")

    for note in prepared.notes:
        st.warning(note)

    tab_overview, tab_segments, tab_scenarios, tab_quality = st.tabs(["Overview", "Profitability drivers", "What-if & goal seek", "Data & methodology"])

    with tab_overview:
        left, right = st.columns([1.45, 1])
        with left:
            dated = frame.dropna(subset=["date"])
            if dated.empty:
                st.info("Add an order-date column to enable the time trend.")
            else:
                monthly = dated.assign(Month=dated["date"].dt.to_period("M").dt.to_timestamp()).groupby("Month").agg(
                    Revenue=("recognized_revenue", "sum"), Contribution=("contribution", "sum")
                ).reset_index()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["Revenue"], name="Retained revenue", mode="lines+markers", line={"color": "#147d73", "width": 3}, fill="tozeroy", fillcolor="rgba(20,125,115,.10)"))
                fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["Contribution"], name="Contribution profit", mode="lines+markers", line={"color": "#d38845", "width": 2.5}))
                fig.update_layout(title="Revenue and contribution over time", height=360, margin={"l": 8, "r": 8, "t": 52, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", legend={"orientation": "h", "y": 1.12}, yaxis_title="INR", hovermode="x unified")
                st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Management Insights")
            for insight in _insights(frame, totals):
                st.markdown(f'<div class="insight">{html.escape(insight)}</div>', unsafe_allow_html=True)
            st.caption("These are descriptive patterns in the selected history. They do not establish causal effects.")

        f1, f2 = st.columns(2)
        with f1:
            st.markdown("#### Cost and sales reconciliation")
            sums = {
                "Retained revenue": totals["revenue"],
                "Product cost": -float(frame["product_cost"].sum()),
                "Delivery cost": -float(frame["delivery_cost"].sum()),
                "Return handling": -float(frame.loc[frame["returned"], "handling_cost"].sum()),
                "Contribution": totals["profit"],
            }
            waterfall = go.Figure(go.Waterfall(
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=list(sums.keys()), y=list(sums.values()),
                connector={"line": {"color": "#cad8d3"}},
                increasing={"marker": {"color": "#147d73"}},
                decreasing={"marker": {"color": "#d38845"}},
                totals={"marker": {"color": "#14252a"}},
                text=[_money(v, True) for v in sums.values()], textposition="outside",
            ))
            waterfall.update_layout(height=340, margin={"l": 8, "r": 8, "t": 20, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", yaxis_title="INR", showlegend=False)
            st.plotly_chart(waterfall, use_container_width=True)
        with f2:
            st.markdown("#### Return and delivery signals")
            return_rows = frame.groupby("return_reason", dropna=False).agg(Orders=("returned", "size"), Returned=("returned", "sum")).reset_index()
            return_rows = return_rows[return_rows["Returned"] > 0].sort_values("Returned", ascending=False)
            if not return_rows.empty:
                return_rows["Return share"] = return_rows["Returned"] / return_rows["Returned"].sum()
                fig = px.bar(return_rows.head(8), x="Returned", y="return_reason", orientation="h", color="Return share", color_continuous_scale=["#dcece6", "#147d73"], title="Returned rows by stated reason")
                fig.update_layout(height=340, margin={"l": 8, "r": 8, "t": 50, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)
            elif np.isfinite(totals["on_time_rate"]):
                st.metric("Average delivery variance", f"{totals['avg_delay']:+.1f} hours", help="Actual minus promised; positive is late.")
                st.info("No returned rows with a stated reason are available in the selected data.")
            else:
                st.info("Return reasons and delivery timings are not available for this selection.")

    with tab_segments:
        available = [(field, label) for field, label in DIMENSIONS.items() if frame[field].nunique() > 1]
        if not available:
            st.info("No category, product, campaign, city, or channel dimension is available in the selected rows.")
        else:
            labels = [label for _, label in available]
            selected_label = st.selectbox("Compare by", labels, key="segment_dimension")
            dimension = next(field for field, label in available if label == selected_label)
            table = _segment_table(frame, dimension)
            sort_col = st.selectbox("Rank segments by", ["Contribution", "Margin", "Returns", "Revenue", "Orders"], key="segment_sort")
            chart_data = table.sort_values(sort_col, ascending=sort_col in {"Contribution", "Margin"}).head(20)
            fig = px.bar(chart_data, x=dimension, y="Contribution", color="Margin", color_continuous_scale=["#c56c48", "#f1d9a8", "#147d73"], hover_data={"Orders": True, "Revenue": ":,.0f", "Returns": ":.1%", "Margin": ":.1%"}, title=f"Contribution by {selected_label.lower()}")
            fig.update_layout(height=420, margin={"l": 8, "r": 8, "t": 52, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", xaxis_title="", yaxis_title="Contribution (INR)", coloraxis_colorbar_title="Margin")
            st.plotly_chart(fig, use_container_width=True)
            display = table.rename(columns={dimension: selected_label, "Returns": "Return rate", "Avg_Rating": "Average rating", "Margin": "Contribution margin"})
            st.dataframe(display.sort_values("Contribution", ascending=True), use_container_width=True, hide_index=True, column_config={"Revenue": st.column_config.NumberColumn(format="₹%.2f"), "Contribution": st.column_config.NumberColumn(format="₹%.2f"), "Return rate": st.column_config.NumberColumn(format="%.1f%%"), "Contribution margin": st.column_config.NumberColumn(format="%.1f%%"), "Average rating": st.column_config.NumberColumn(format="%.2f")})

        st.markdown("#### Discount and contribution relationship")
        if frame["discount_pct"].nunique() > 1:
            discounts = frame.assign(Discount_band=pd.cut(frame["discount_pct"], bins=min(10, max(2, frame["discount_pct"].nunique())), duplicates="drop")).groupby("Discount_band", observed=True).agg(
                Orders=("contribution", "size"), Avg_Contribution=("contribution", "mean"), Return_rate=("returned", "mean"), Avg_Discount=("discount_pct", "mean")
            ).reset_index()
            discounts["Band"] = discounts["Discount_band"].astype(str)
            fig = px.scatter(discounts, x="Avg_Discount", y="Avg_Contribution", size="Orders", color="Return_rate", hover_data={"Orders": True, "Return_rate": ":.1%", "Avg_Contribution": ":,.0f"}, color_continuous_scale=["#e8c986", "#147d73"], title="Historical discount bands: average contribution per row")
            fig.update_layout(height=350, margin={"l": 8, "r": 8, "t": 52, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", xaxis_title="Average discount (%)", yaxis_title="Contribution per row (INR)")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This chart shows historical association. It does not estimate the causal effect of changing discounts.")
        else:
            st.info("A discount percentage field is not available, or it has only one distinct value.")

    with tab_scenarios:
        st.markdown("### Compare a hypothetical operating plan")
        st.write("Adjust one or more levers to compare an estimate with the selected historical baseline. These controls assume order volume and costs stay constant except where the chosen lever directly changes them.")
        caps = max_controls(frame)
        c1, c2 = st.columns(2)
        with c1:
            price_pct = st.slider("Price uplift on retained sales (%)", 0.0, caps["price"], 0.0, 0.5, help="Applied after any discount reduction. Assumes volume and return incidence do not respond to price.")
            discount_pp = st.slider("Reduce discount by (percentage points)", 0.0, caps["discount"] or 0.5, 0.0, 0.5, disabled=caps["discount"] == 0, help="Capped at each row's historical discount. Applies only to sales retained after returns.")
        with c2:
            delivery_pct = st.slider("Reduce delivery cost (%)", 0.0, caps["delivery"] or 1.0, 0.0, 1.0, disabled=caps["delivery"] == 0)
            return_pct = st.slider("Prevent this share of current returns (%)", 0.0, 100.0 if caps["returns"] else 1.0, 0.0, 5.0 if caps["returns"] else 1.0, disabled=caps["returns"] == 0, help="Assumes prevented returns retain their net sales and avoid return-handling cost; product and delivery cost remain.")
        scenario = scenario_result(frame, price_pct, discount_pp, delivery_pct, return_pct)
        baseline = summarize(frame)
        st.markdown("#### Historical baseline vs scenario estimate")
        a, b, c = st.columns(3)
        a.metric("Contribution profit", _money(scenario["profit"], True), delta=_money(scenario["profit_delta"], True), help="Scenario estimate.")
        b.metric("Retained revenue", _money(scenario["revenue"], True), delta=_money(scenario["revenue_delta"], True))
        c.metric("Contribution margin", _margin(scenario["margin"]), delta=f"{(scenario['margin'] - baseline['margin']):+.1%}" if np.isfinite(scenario["margin"] - baseline["margin"]) else None)
        compare = pd.DataFrame({"Measure": ["Retained revenue", "Contribution profit"], "Historical": [baseline["revenue"], baseline["profit"]], "Scenario estimate": [scenario["revenue"], scenario["profit"]]})
        fig = px.bar(compare.melt(id_vars="Measure", var_name="View", value_name="INR"), x="Measure", y="INR", color="View", barmode="group", color_discrete_map={"Historical": "#9aaba6", "Scenario estimate": "#147d73"}, title="Current history compared with hypothetical scenario")
        fig.update_layout(height=330, margin={"l": 8, "r": 8, "t": 52, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", yaxis_title="INR")
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Scenario assumptions and limits"):
            st.markdown("- A price uplift changes retained revenue proportionally; no demand elasticity or competitor response is available.\n- Discount recovery is capped at the discount recorded on each row.\n- Prevented returns recover that row's net sales and avoid its return-handling cost. Product and delivery costs remain incurred.\n- Delivery savings apply to recorded delivery cost only.\n- The levers combine once in a single profit equation; return prevention determines which transactions retain revenue, discount recovery is applied to those transactions, and the price uplift applies after discount recovery.\n- These are scenario estimates for decision support, not guaranteed benefits or causal findings.")

        st.divider()
        st.markdown("### Goal seek")
        st.write("Set a contribution-profit or contribution-margin target for the currently filtered rows. The search looks for the lowest combined normalized intervention effort on a discrete grid.")
        with st.form("goal_form"):
            kind = st.radio("Target measure", ["Contribution profit (INR)", "Contribution margin (%)"], horizontal=True)
            default_target = max(0.0, baseline["profit"] * 1.1) if kind.startswith("Contribution profit") else max(0.0, (baseline["margin"] if np.isfinite(baseline["margin"]) else 0.0) * 100 + 2)
            goal_value = st.number_input("Target", min_value=0.0, value=float(default_target), step=1000.0 if kind.startswith("Contribution profit") else 1.0)
            submitted = st.form_submit_button("Find a feasible intervention mix", type="primary")
        if submitted:
            target_kind = "profit" if kind.startswith("Contribution profit") else "margin"
            search = goal_search(frame, goal_value, target_kind)
            if search["solutions"]:
                best = search["solutions"][0]
                st.success("A grid solution was found under the stated caps and assumptions. It is the lowest normalized effort among the combinations searched.")
                st.dataframe(pd.DataFrame([{
                    "Price uplift (%)": best["price"], "Discount reduction (pp)": best["discount"],
                    "Delivery cost reduction (%)": best["delivery"], "Current returns prevented (%)": best["returns"],
                    "Estimated contribution": best["profit"], "Estimated margin (%)": best["margin"],
                    "Normalized effort (sum)": best["effort"],
                }]), use_container_width=True, hide_index=True, column_config={
                    "Estimated contribution": st.column_config.NumberColumn(format="₹%.2f"),
                    "Estimated margin (%)": st.column_config.NumberColumn(format="%.2f%%"),
                })
                st.caption("Search method: 11 levels (including zero and the maximum) for each of four controls; combinations are ranked by the sum of each control's share of its cap. A grid solution is a candidate for evaluation, not a recommendation or forecast.")
            elif search["proven_unattainable"]:
                st.error(f"This profit target is unattainable within the stated control limits: even the maximum permitted intervention mix estimates {_money(search['best_at_caps']['profit'], True)}. This conclusion assumes non-negative financial inputs and the scenario model described above.")
            else:
                st.warning("The search did not find a solution on its 11-level-per-control grid. This is not proof that no continuous combination could meet the target.")
                best = search["best_at_caps"]
                st.caption(f"At all intervention caps, the estimate is {_money(best['profit'], True)} contribution and {_margin(best['margin'])} margin. Grid search covers price ≤ {search['caps']['price']:.0f}%, discount reduction ≤ {search['caps']['discount']:.1f} pp, delivery savings ≤ {search['caps']['delivery']:.0f}%, and prevention of ≤ {search['caps']['returns']:.0f}% of current returns.")

    with tab_quality:
        st.markdown("### Data coverage and preparation")
        left, right = st.columns(2)
        with left:
            st.write(f"**Rows received:** {prepared.input_rows:,}  \n**Rows analyzed:** {len(prepared.data):,}  \n**Columns received:** {len(prepared.source_columns)} recognized concepts; {len(prepared.data.columns)} analysis fields.")
            quality = pd.DataFrame([
                {"Field": "Order date", "Available": prepared.source_columns["order_date"] is not None, "Coverage": f"{frame['date'].notna().mean():.1%}"},
                {"Field": "Customer rating", "Available": prepared.source_columns["rating"] is not None, "Coverage": f"{frame['rating'].notna().mean():.1%}"},
                {"Field": "Return indicator", "Available": prepared.source_columns["returned"] is not None, "Coverage": f"{frame['returned'].notna().mean():.1%}"},
                {"Field": "Delivery performance", "Available": prepared.source_columns["promised_hours"] is not None and prepared.source_columns["actual_hours"] is not None, "Coverage": f"{frame[['promised_hours','actual_hours']].dropna().shape[0] / max(1,len(frame)):.1%}"},
                *[{"Field": DIMENSIONS[f], "Available": prepared.source_columns[f] is not None, "Coverage": f"{(frame[f] != 'Unknown').mean():.1%}"} for f in DIMENSIONS],
            ])
            st.dataframe(quality, use_container_width=True, hide_index=True)
        with right:
            st.markdown("#### Calculation check")
            st.metric("Recalculated contribution", _money(float(frame["contribution"].sum()), True))
            st.caption("Computed from retained sales and cost components. If the upload includes a reported contribution-profit field, row-level differences above ₹0.02 are disclosed in the data-quality notes.")
            st.markdown("#### Input privacy")
            st.info("Uploaded CSVs are processed in this browser session's app memory only. The app does not save uploaded files or derived rows to disk, use a shared cache, or send data to an external analytics service. Removing or replacing the file clears the prior analysis on rerun. Do not upload confidential or personal data to this public classroom app.")


def main() -> None:
    with st.sidebar:
        st.markdown("## ◈ Profitability Studio")
        st.markdown("Upload an order-level CSV to begin.")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"], accept_multiple_files=False, help="The filename can be anything. File contents are analyzed in memory for this session.")
        st.warning("Please do not upload confidential or personal data to this public classroom application.")
        st.caption("Required: sales amount and product cost (total cost, or unit cost plus units). Other fields add more diagnostics.")

    upload_signature = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded is not None else None
    prior_signature = st.session_state.get("upload_signature")
    if prior_signature != upload_signature:
        for key in list(st.session_state.keys()):
            if key.startswith("filter_") or key in {"segment_dimension", "segment_sort", "goal_form", "Target measure", "Target"}:
                del st.session_state[key]
        st.session_state["upload_signature"] = upload_signature

    if uploaded is None:
        st.markdown('<div class="hero"><div class="eyebrow">Management decision support</div><h1>Commerce Profitability Studio</h1><div class="subtle">Understand where contribution is earned or lost, then compare practical choices against the selected history.</div></div>', unsafe_allow_html=True)
        st.markdown("### Start with an order-level CSV")
        st.write("Upload your file using the control in the sidebar. It can have any filename. The app does not assume that a local dataset is present.")
        st.markdown("**Minimum financial fields**")
        st.markdown("- Sales amount: `Net_Sales`/`Revenue`, or `Gross_Sales` plus an optional `Discount_Pct`\n- Product cost: a total product-cost field, or `Unit_Cost` and `Units")
        st.caption("Optional fields such as returns, delivery cost, date, customer rating, city, product, campaign, and channel unlock additional analysis.")
        st.info("Uploads and derived results stay in server memory for your session. This is a public classroom application; do not upload confidential or personal information.")
        return

    try:
        raw = pd.read_csv(uploaded, low_memory=False)
        prepared = prepare_data(raw)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError):
        st.error("I couldn't read this file as a CSV. Save it as a UTF-8 comma-separated file with one header row and try again.")
        return
    except DataValidationError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # show a safe, useful message without logging file contents
        st.error(f"The file could not be prepared for analysis ({type(exc).__name__}). Check that its headers and financial values are consistent, then try again.")
        return

    filtered = _filter_data(prepared.data)
    _render_dashboard(filtered, prepared)


if __name__ == "__main__":
    main()
