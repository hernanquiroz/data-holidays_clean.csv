from pathlib import Path
import joblib
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from data_prep import generate_sample_sales, load_and_build_features

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"


def main() -> None:
    sales_path = DATA_DIR / "sample_sales.csv"
    holidays_path = DATA_DIR / "holidays_events.csv"

    if not sales_path.exists():
        generate_sample_sales(sales_path)

    df = load_and_build_features(sales_path, holidays_path)
    feature_cols = [
        "day_of_week", "day_of_month", "month", "is_weekend", "is_holiday",
        "lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_std_7",
    ]

    # Split temporal (últimos 30 días para validación)
    cutoff = df["date"].max() - pd.Timedelta(days=30)
    train_df = df[df["date"] <= cutoff]
    val_df = df[df["date"] > cutoff]

    sku_encoded_train = train_df["sku"].astype("category")
    sku_encoded_val = pd.Categorical(val_df["sku"], categories=sku_encoded_train.cat.categories)

    X_train = train_df[feature_cols].assign(sku_code=sku_encoded_train.cat.codes)
    y_train = train_df["units_sold"]
    X_val = val_df[feature_cols].assign(sku_code=sku_encoded_val.codes)
    y_val = val_df["units_sold"]

    model = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "categories": list(sku_encoded_train.cat.categories),
            "feature_cols": feature_cols,
            "val_mae": float(mae),
        },
        MODELS_DIR / "demand_model.pkl",
    )

    # Prophet por SKU (ejemplo con el primer SKU para baseline de tendencia/estacionalidad)
    first_sku = train_df["sku"].iloc[0]
    p_df = train_df[train_df["sku"] == first_sku][["date", "units_sold"]].rename(
        columns={"date": "ds", "units_sold": "y"}
    )
    prophet_model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
    prophet_model.fit(p_df)
    joblib.dump({"sku": first_sku, "model": prophet_model}, MODELS_DIR / "prophet_model.pkl")

    print(f"Entrenamiento listo. MAE validación (30d): {mae:.2f} unidades")


if __name__ == "__main__":
    main()
