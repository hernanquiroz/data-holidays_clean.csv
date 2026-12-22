from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from data_prep import load_and_build_features
from inventory import recommend_order

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def load_current_stock(stock_path: Path, skus: list[str]) -> dict[str, float]:
    """Lee stock actual y lead time por SKU; usa valores por defecto si no existe CSV."""
    defaults = {
        sku: {"current_stock": 20.0, "lead_time_days": 3, "service_level_z": 1.65}
        for sku in skus
    }
    if not stock_path.exists():
        return defaults

    stock_df = pd.read_csv(stock_path)
    for _, row in stock_df.iterrows():
        sku = row["sku"]
        if sku in defaults:
            defaults[sku] = {
                "current_stock": float(row.get("current_stock", 20.0)),
                "lead_time_days": int(row.get("lead_time_days", 3)),
                "service_level_z": float(row.get("service_level_z", 1.65)),
            }
    return defaults


def main(horizon_days: int = 7) -> None:
    sales_path = DATA_DIR / "sample_sales.csv"
    holidays_path = DATA_DIR / "holidays_events.csv"
    stock_path = DATA_DIR / "stock_actual.csv"
    bundle_path = MODELS_DIR / "demand_model.pkl"

    if not bundle_path.exists():
        raise FileNotFoundError("Primero ejecuta `python src/train.py` para generar models/demand_model.pkl")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    categories = bundle["categories"]
    feature_cols = bundle["feature_cols"]

    df = load_and_build_features(sales_path, holidays_path)
    latest_date = df["date"].max()

    # Tomamos el último registro conocido por SKU como base para proyectar N días
    last_rows = (
        df.sort_values("date")
        .groupby("sku", as_index=False)
        .last()
    )

    stock_cfg = load_current_stock(stock_path, last_rows["sku"].tolist())
    orders = []

    for _, row in last_rows.iterrows():
        sku = row["sku"]
        cfg = stock_cfg[sku]
        cat_map = {c: i for i, c in enumerate(categories)}
        sku_code = cat_map.get(sku, -1)

        # Predicción diaria recursiva sencilla para el horizonte solicitado
        hist_units = (
            df[df["sku"] == sku]
            .sort_values("date")["units_sold"]
            .tail(28)
            .tolist()
        )
        preds_horizon = []
        current_date = latest_date

        for _ in range(horizon_days):
            current_date = current_date + pd.Timedelta(days=1)
            lag_1 = hist_units[-1]
            lag_7 = hist_units[-7] if len(hist_units) >= 7 else lag_1
            lag_14 = hist_units[-14] if len(hist_units) >= 14 else lag_7
            lag_28 = hist_units[-28] if len(hist_units) >= 28 else lag_14
            roll_mean_7 = float(np.mean(hist_units[-7:]))
            roll_std_7 = float(np.std(hist_units[-7:], ddof=1)) if len(hist_units) >= 2 else 1.0

            feat_map = {
                "day_of_week": current_date.dayofweek,
                "day_of_month": current_date.day,
                "month": current_date.month,
                "is_weekend": int(current_date.dayofweek in (5, 6)),
                "is_holiday": int(row.get("is_holiday", 0)),
                "lag_1": lag_1,
                "lag_7": lag_7,
                "lag_14": lag_14,
                "lag_28": lag_28,
                "rolling_mean_7": roll_mean_7,
                "rolling_std_7": roll_std_7,
                "sku_code": sku_code,
            }
            X_next = pd.DataFrame([[feat_map[c] for c in feature_cols] + [sku_code]], columns=feature_cols + ["sku_code"])
            pred_units = max(0.0, float(model.predict(X_next)[0]))
            preds_horizon.append(pred_units)
            hist_units.append(pred_units)

        avg_daily = float(np.mean(preds_horizon))
        std_daily = float(np.std(preds_horizon, ddof=1)) if len(preds_horizon) > 1 else roll_std_7

        rec = recommend_order(
            avg_daily_demand=avg_daily,
            std_daily_demand=max(std_daily, 0.5),
            lead_time_days=cfg["lead_time_days"],
            current_stock=cfg["current_stock"],
            service_level_z=cfg["service_level_z"],
        )

        orders.append({
            "fecha_base": latest_date.strftime("%Y-%m-%d"),
            "sku": sku,
            "demanda_diaria_estimada": round(avg_daily, 1),
            "demanda_horizonte_7d": round(sum(preds_horizon), 1),
            "stock_actual": cfg["current_stock"],
            "lead_time_dias": cfg["lead_time_days"],
            "stock_seguridad": rec["safety_stock"],
            "punto_reorden_rop": rec["reorder_point_rop"],
            "orden_compra_sugerida": rec["suggested_order_units"],
            "prioridad": "ALTA" if rec["suggested_order_units"] > 0 else "OK",
        })

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(orders).sort_values(
        by=["orden_compra_sugerida", "demanda_horizonte_7d"], ascending=[False, False]
    )
    out_path = REPORTS_DIR / "ordenes_compra_hoy.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Reporte generado en: {out_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main(horizon_days=7)
