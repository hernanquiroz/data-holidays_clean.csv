from pathlib import Path
import numpy as np
import pandas as pd


def generate_sample_sales(output_path: Path, days: int = 730, seed: int = 42) -> pd.DataFrame:
    """Genera un dataset demo de ventas diarias para validar el flujo comercial."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    skus = ["SKU_CAFE", "SKU_PAN", "SKU_FARM_ANALGESICO"]
    rows = []

    for sku in skus:
        base = {"SKU_CAFE": 45, "SKU_PAN": 80, "SKU_FARM_ANALGESICO": 30}[sku]
        for d in dates:
            dow_boost = 1.25 if d.dayofweek in (4, 5, 6) else 1.0
            season = 1.0 + 0.15 * np.sin(2 * np.pi * d.dayofyear / 365.25)
            noise = rng.normal(1.0, 0.12)
            units = max(0, int(round(base * dow_boost * season * noise)))
            rows.append({"date": d, "sku": sku, "units_sold": units, "unit_price": 12.0})

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_and_build_features(sales_path: Path, holidays_path: Path | None = None) -> pd.DataFrame:
    sales = pd.read_csv(sales_path)
    sales["date"] = pd.to_datetime(sales["date"])
    sales = sales.sort_values(["sku", "date"]).reset_index(drop=True)

    # Features temporales y rezagos (evitando fuga de datos)
    sales["day_of_week"] = sales["date"].dt.dayofweek
    sales["day_of_month"] = sales["date"].dt.day
    sales["month"] = sales["date"].dt.month
    sales["is_weekend"] = sales["day_of_week"].isin([5, 6]).astype(int)

    for lag in (1, 7, 14, 28):
        sales[f"lag_{lag}"] = sales.groupby("sku")["units_sold"].shift(lag)

    sales["rolling_mean_7"] = (
        sales.groupby("sku")["units_sold"].transform(lambda s: s.shift(1).rolling(7).mean())
    )
    sales["rolling_std_7"] = (
        sales.groupby("sku")["units_sold"].transform(lambda s: s.shift(1).rolling(7).std())
    )

    # Integración opcional de festivos (ej. holidays_events.csv alineado por mes-día si no coincide el año)
    sales["is_holiday"] = 0
    if holidays_path and holidays_path.exists():
        hol = pd.read_csv(holidays_path)
        if "date" in hol.columns:
            hol["date"] = pd.to_datetime(hol["date"])
            hol_md = set(hol["date"].dt.strftime("%m-%d"))
            sales["is_holiday"] = sales["date"].dt.strftime("%m-%d").isin(hol_md).astype(int)

    return sales.dropna().reset_index(drop=True)
