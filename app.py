import streamlit as st
import pandas as pd
import joblib

from src.data_loader import load_sales_data
from src.preprocessing import clean_sales_data

from src.analytics import (
    get_kpis,
    get_product_performance,
    get_category_performance,
    get_city_performance,
    get_monthly_sales
)

from src.forecasting import forecast_future_sales


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="SmartSales AI",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# HEADER
# =========================================================

st.title("📊 SmartSales AI")
st.caption(
    "Universal Data Analytics & Sales Intelligence Platform"
)

st.divider()


# =========================================================
# FILE UPLOAD
# =========================================================

st.sidebar.header("📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)


# =========================================================
# LOAD DATA
# =========================================================

try:

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

    else:

        df = load_sales_data("data/sales.csv")

except Exception as e:

    st.error(f"Unable to load CSV: {e}")
    st.stop()


# =========================================================
# BASIC CLEANING
# =========================================================

if df.empty:

    st.error("The uploaded CSV is empty.")
    st.stop()


# Clean column names
df.columns = (
    df.columns
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)


# =========================================================
# DATASET DETECTION
# =========================================================

sales_columns = {
    "date",
    "product",
    "category",
    "city",
    "quantity",
    "unit_price",
    "discount"
}

is_sales_data = sales_columns.issubset(
    set(df.columns)
)


# =========================================================
# =========================================================
# GENERIC CSV DASHBOARD
# =========================================================
# =========================================================

if not is_sales_data:

    st.header("📊 Data Analytics Dashboard")

    st.success(
        f"Dataset uploaded successfully — "
        f"{len(df):,} rows × {len(df.columns):,} columns"
    )


    # -----------------------------------------------------
    # GENERIC FILTERS
    # -----------------------------------------------------

    st.sidebar.header("⚙️ Data Filters")


    # Date-like columns
    date_columns = []

    for column in df.columns:

        if (
            "date" in column
            or "time" in column
            or "year" in column
        ):

            date_columns.append(column)


    selected_date_column = None

    if date_columns:

        selected_date_column = st.sidebar.selectbox(
            "📅 Date Column",
            ["None"] + date_columns
        )


    # Categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()


    selected_category_column = None

    if categorical_columns:

        selected_category_column = st.sidebar.selectbox(
            "🏷️ Filter Column",
            ["None"] + categorical_columns
        )


    # Apply generic filters
    generic_filtered_df = df.copy()


    # Date filtering
    if (
        selected_date_column
        and selected_date_column != "None"
    ):

        converted_dates = pd.to_datetime(
            generic_filtered_df[selected_date_column],
            errors="coerce"
        )

        valid_dates = converted_dates.dropna()

        if not valid_dates.empty:

            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()

            date_range = st.sidebar.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )

            if len(date_range) == 2:

                start_date = pd.Timestamp(
                    date_range[0]
                )

                end_date = pd.Timestamp(
                    date_range[1]
                )

                generic_filtered_df = (
                    generic_filtered_df[
                        (converted_dates >= start_date)
                        &
                        (converted_dates <= end_date)
                    ]
                )


    # Category filter
    if (
        selected_category_column
        and selected_category_column != "None"
    ):

        values = (
            generic_filtered_df[
                selected_category_column
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        values = sorted(values)

        selected_value = st.sidebar.selectbox(
            f"Filter {selected_category_column}",
            ["All"] + values
        )

        if selected_value != "All":

            generic_filtered_df = (
                generic_filtered_df[
                    generic_filtered_df[
                        selected_category_column
                    ].astype(str)
                    == selected_value
                ]
            )


    # -----------------------------------------------------
    # GENERIC KPIs
    # -----------------------------------------------------

    st.subheader("📌 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Rows",
            f"{len(generic_filtered_df):,}"
        )

    with col2:

        st.metric(
            "Columns",
            f"{len(generic_filtered_df.columns):,}"
        )

    with col3:

        st.metric(
            "Missing Values",
            f"{int(generic_filtered_df.isna().sum().sum()):,}"
        )

    with col4:

        st.metric(
            "Duplicate Rows",
            f"{int(generic_filtered_df.duplicated().sum()):,}"
        )


    st.divider()


    # -----------------------------------------------------
    # DATA PREVIEW
    # -----------------------------------------------------

    st.subheader("📋 Data Preview")

    st.dataframe(
        generic_filtered_df,
        use_container_width=True,
        hide_index=True
    )


    st.divider()


    # -----------------------------------------------------
    # NUMERIC ANALYSIS
    # -----------------------------------------------------

    numeric_columns = generic_filtered_df.select_dtypes(
        include="number"
    ).columns.tolist()


    if numeric_columns:

        st.subheader("📈 Numeric Analysis")

        selected_numeric = st.selectbox(
            "Select Numeric Column",
            numeric_columns
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Average",
                f"{generic_filtered_df[selected_numeric].mean():,.2f}"
            )

        with col2:

            st.metric(
                "Total",
                f"{generic_filtered_df[selected_numeric].sum():,.2f}"
            )

        st.line_chart(
            generic_filtered_df[selected_numeric]
        )

    else:

        st.info(
            "No numeric columns available."
        )


    st.divider()


    # -----------------------------------------------------
    # CATEGORY ANALYSIS
    # -----------------------------------------------------

    if categorical_columns:

        st.subheader("📊 Category Analysis")

        chart_column = st.selectbox(
            "Select Category Column",
            categorical_columns,
            key="generic_chart_column"
        )

        category_counts = (
            generic_filtered_df[chart_column]
            .astype(str)
            .value_counts()
            .head(15)
        )

        st.bar_chart(
            category_counts
        )

    else:

        st.info(
            "No categorical columns available."
        )


    st.divider()


    # -----------------------------------------------------
    # COLUMN INFORMATION
    # -----------------------------------------------------

    st.subheader("🔎 Column Information")

    column_info = pd.DataFrame({
        "Column": generic_filtered_df.columns,
        "Data Type": [
            str(generic_filtered_df[column].dtype)
            for column in generic_filtered_df.columns
        ],
        "Missing Values": [
            int(generic_filtered_df[column].isna().sum())
            for column in generic_filtered_df.columns
        ],
        "Unique Values": [
            int(generic_filtered_df[column].nunique())
            for column in generic_filtered_df.columns
        ]
    })

    st.dataframe(
        column_info,
        use_container_width=True,
        hide_index=True
    )


    st.divider()

    st.caption(
        "SmartSales AI • Universal CSV Analytics"
    )


    # IMPORTANT:
    # Generic CSV ke liye Sales Dashboard
    # neeche execute nahi hoga.
    st.stop()


# =========================================================
# =========================================================
# SALES DATA
# =========================================================
# =========================================================

try:

    df = clean_sales_data(df)

except Exception as e:

    st.error(
        f"Sales data processing error: {e}"
    )

    st.stop()


# =========================================================
# SALES FILTERS
# =========================================================

st.sidebar.header("⚙️ Sales Filters")


# Date
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df = df.dropna(
    subset=["date"]
)


if df.empty:

    st.error(
        "No valid dates found in the sales dataset."
    )

    st.stop()


min_date = df["date"].min().date()
max_date = df["date"].max().date()


date_range = st.sidebar.date_input(
    "📅 Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)


# City
cities = [
    "All"
] + sorted(
    df["city"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


selected_city = st.sidebar.selectbox(
    "📍 City",
    cities
)


# Category
categories = [
    "All"
] + sorted(
    df["category"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


selected_category = st.sidebar.selectbox(
    "📂 Category",
    categories
)


# Product
products = [
    "All"
] + sorted(
    df["product"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


selected_product = st.sidebar.selectbox(
    "🏷️ Product",
    products
)


# =========================================================
# APPLY SALES FILTERS
# =========================================================

filtered_df = df.copy()


if len(date_range) == 2:

    start_date = pd.Timestamp(
        date_range[0]
    )

    end_date = pd.Timestamp(
        date_range[1]
    )

    filtered_df = filtered_df[
        (filtered_df["date"] >= start_date)
        &
        (filtered_df["date"] <= end_date)
    ]


if selected_city != "All":

    filtered_df = filtered_df[
        filtered_df["city"].astype(str)
        == selected_city
    ]


if selected_category != "All":

    filtered_df = filtered_df[
        filtered_df["category"].astype(str)
        == selected_category
    ]


if selected_product != "All":

    filtered_df = filtered_df[
        filtered_df["product"].astype(str)
        == selected_product
    ]


if filtered_df.empty:

    st.warning(
        "No sales data found for selected filters."
    )

    st.stop()


# =========================================================
# SALES DASHBOARD
# =========================================================

st.header("💰 Sales Intelligence Dashboard")


# =========================================================
# BUSINESS OVERVIEW
# =========================================================

st.subheader("📌 Business Overview")

kpis = get_kpis(
    filtered_df
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Total Revenue",
        f"₹{kpis['total_revenue']:,.0f}"
    )


with col2:

    st.metric(
        "Total Orders",
        f"{kpis['total_orders']:,}"
    )


with col3:

    st.metric(
        "Units Sold",
        f"{kpis['total_units']:,}"
    )


with col4:

    st.metric(
        "Average Order Value",
        f"₹{kpis['average_order_value']:,.0f}"
    )


st.divider()


# =========================================================
# MONTHLY REVENUE
# =========================================================

st.subheader("📈 Monthly Revenue")


monthly_sales = get_monthly_sales(
    filtered_df
)


monthly_sales["date"] = pd.to_datetime(
    monthly_sales["date"]
)


st.line_chart(
    monthly_sales.set_index("date")["revenue"]
)


# =========================================================
# PRODUCTS & CATEGORY
# =========================================================

col1, col2 = st.columns(2)


with col1:

    st.subheader("🏆 Top Products")

    product_data = get_product_performance(
        filtered_df
    )

    st.bar_chart(
        product_data
        .set_index("product")["revenue"]
        .head(10)
    )


with col2:

    st.subheader("📂 Category Performance")

    category_data = get_category_performance(
        filtered_df
    )

    st.bar_chart(
        category_data
        .set_index("category")["revenue"]
    )


# =========================================================
# CITY PERFORMANCE
# =========================================================

st.subheader("📍 City Performance")


city_data = get_city_performance(
    filtered_df
)


st.bar_chart(
    city_data.set_index("city")["revenue"]
)


# =========================================================
# AI SALES FORECAST
# =========================================================

st.divider()

st.subheader("🤖 AI Sales Forecast")

st.caption(
    "Forecast generated using the trained historical sales model."
)


try:

    model = joblib.load(
        "models/sales_forecast.pkl"
    )


    forecast_days = st.slider(
        "Forecast Days",
        min_value=7,
        max_value=30,
        value=30
    )


    forecast_data = forecast_future_sales(
        df,
        model,
        days=forecast_days
    )


    st.line_chart(
        forecast_data
        .set_index("date")["forecast"]
    )


    expected_revenue = (
        forecast_data["forecast"].sum()
    )


    st.metric(
        f"Expected Revenue — Next {forecast_days} Days",
        f"₹{expected_revenue:,.0f}"
    )


    st.dataframe(
        forecast_data,
        use_container_width=True,
        hide_index=True
    )


except Exception as e:

    st.warning(
        f"Forecast could not be generated: {e}"
    )


# =========================================================
# FILTERED SALES DATA
# =========================================================

st.subheader("📋 Filtered Sales Data")


st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "SmartSales AI • Sales Intelligence Platform"
)