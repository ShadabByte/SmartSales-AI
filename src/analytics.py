import pandas as pd


def get_kpis(df):
    """Calculate main business KPIs."""

    total_revenue = df["revenue"].sum()
    total_orders = len(df)
    total_units = df["quantity"].sum()

    average_order_value = (
        total_revenue / total_orders
        if total_orders > 0
        else 0
    )

    return {
        "total_revenue": round(total_revenue, 2),
        "total_orders": total_orders,
        "total_units": total_units,
        "average_order_value": round(average_order_value, 2)
    }


def get_product_performance(df):
    """Calculate product-wise performance."""

    result = (
        df.groupby("product")
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            orders=("product", "count")
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
    )

    return result


def get_category_performance(df):
    """Calculate category-wise performance."""

    result = (
        df.groupby("category")
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum")
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
    )

    return result


def get_city_performance(df):
    """Calculate city-wise performance."""

    result = (
        df.groupby("city")
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum")
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
    )

    return result


def get_monthly_sales(df):
    """Calculate monthly revenue."""

    result = (
        df.groupby(
            df["date"].dt.to_period("M")
        )["revenue"]
        .sum()
        .reset_index()
    )

    result["date"] = result["date"].astype(str)

    return result