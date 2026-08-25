import os
import joblib

from src.data_loader import load_sales_data, validate_columns
from src.preprocessing import clean_sales_data
from src.forecasting import train_forecasting_model


DATA_PATH = "data/sales.csv"
MODEL_PATH = "models/sales_forecast.pkl"


def main():

    print("Loading data...")

    df = load_sales_data(DATA_PATH)

    print("Validating data...")

    validate_columns(df)

    print("Cleaning data...")

    df = clean_sales_data(df)

    print("Training forecasting model...")

    model, mae, rmse = train_forecasting_model(df)

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel training completed!")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    main()