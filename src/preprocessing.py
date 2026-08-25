import pandas as pd


def clean_sales_data(df):
    """Clean and prepare sales data."""

    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Convert date
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    # Convert numeric columns
    numeric_columns = [
        "quantity",
        "unit_price",
        "discount"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Fill missing numeric values
    for column in numeric_columns:
        df[column] = df[column].fillna(0)

    # Remove invalid records
    df = df[df["quantity"] > 0]
    df = df[df["unit_price"] > 0]

    # Keep discount between 0 and 100%
    df["discount"] = df["discount"].clip(0, 1)

    # Calculate revenue
    df["revenue"] = (
        df["quantity"]
        * df["unit_price"]
        * (1 - df["discount"])
    )

    # Round revenue
    df["revenue"] = df["revenue"].round(2)

    return df