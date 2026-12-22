import math


def recommend_order(
    avg_daily_demand: float,
    std_daily_demand: float,
    lead_time_days: int,
    current_stock: float,
    service_level_z: float = 1.65,  # ~95% nivel de servicio
) -> dict:
    """Calcula stock de seguridad, punto de reorden (ROP) y pedido sugerido."""
    safety_stock = service_level_z * std_daily_demand * math.sqrt(max(lead_time_days, 1))
    rop = (avg_daily_demand * lead_time_days) + safety_stock
    order_qty = max(0.0, math.ceil(rop - current_stock))

    return {
        "safety_stock": round(safety_stock, 1),
        "reorder_point_rop": round(rop, 1),
        "suggested_order_units": int(order_qty),
    }
