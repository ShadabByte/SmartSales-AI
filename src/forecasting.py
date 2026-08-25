import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def prepare_forecasting_data(df):
    """Prepare daily sales data for forecasting."""

    daily_sales = (
        df.groupby("date")["revenue"]
        .sum()
        .reset_index()
        .sort_values("date")
    )

    # Create lag features
    daily_sales["lag_1"] = daily_sales["revenue"].shift(1)
    daily_sales["lag_7"] = daily_sales["revenue"].shift(7)
    daily_sales["lag_14"] = daily_sales["revenue"].shift(14)

    # Calendar features
    daily_sales["day_of_week"] = (
        daily_sales["date"].dt.dayofweek
    )

    daily_sales["month"] = (
        daily_sales["date"].dt.month
    )

    daily_sales = daily_sales.dropna()

    return daily_sales


def train_forecasting_model(df):
    """Train Random Forest sales forecasting model."""

    data = prepare_forecasting_data(df)

    features = [
        "lag_1",
        "lag_7",
        "lag_14",
        "day_of_week",
        "month"
    ]

    X = data[features]
    y = data["revenue"]

    # Time-based split
    split_index = int(len(data) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    return model, mae, rmse

def forecast_future_sales(df, model, days=30):
    """Generate future sales forecast."""

    daily_sales = (
        df.groupby("date")["revenue"]
        .sum()
        .sort_index()
    )

    history = daily_sales.copy()

    predictions = []

    for _ in range(days):

        next_date = history.index[-1] + pd.Timedelta(days=1)

        lag_1 = history.iloc[-1]

        lag_7 = (
            history.iloc[-7]
            if len(history) >= 7
            else history.mean()
        )

        lag_14 = (
            history.iloc[-14]
            if len(history) >= 14
            else history.mean()
        )

        features = pd.DataFrame([{
            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "day_of_week": next_date.dayofweek,
            "month": next_date.month
        }])

        prediction = model.predict(features)[0]

        prediction = max(0, prediction)

        predictions.append({
            "date": next_date,
            "forecast": prediction
        })

        history.loc[next_date] = prediction

    return pd.DataFrame(predictions)