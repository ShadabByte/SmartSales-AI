import pandas as pd


def load_sales_data(file_path):
    """Load CSV data."""

    df = pd.read_csv(file_path)

    # Clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    return df


def validate_columns(df):
    """Basic validation for uploaded datasets."""

    if df.empty:
        raise ValueError("Uploaded CSV is empty.")

    if len(df.columns) == 0:
        raise ValueError("No columns found in uploaded CSV.")

    return True


def detect_data_type(df):
    """Automatically detect dataset type."""

    columns = set(df.columns)

    sales_keywords = {
        "date",
        "product",
        "quantity",
        "revenue",
        "sales",
        "price",
        "unit_price",
        "profit"
    }

    customer_keywords = {
        "customer",
        "customer_id",
        "customer_name",
        "email"
    }

    sales_score = len(
        columns.intersection(sales_keywords)
    )

    customer_score = len(
        columns.intersection(customer_keywords)
    )

    if sales_score >= 2:
        return "sales"

    if customer_score >= 1:
        return "customer"

    return "generic"