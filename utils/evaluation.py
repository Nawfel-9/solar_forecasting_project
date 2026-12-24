"""What a plant saves, hour by hour."""
import pandas as pd

from utils.config_loader import CONFIG


def scale_to(capacity_kw: float) -> float:
    """Size of a plant compared with the reference plant of the forecast."""
    reference = CONFIG["lstm_reference_system"]
    return capacity_kw / (reference["num_panels"] * reference["panel_capacity_w"] / 1000)


def calculate_financial_summary(rows: pd.DataFrame, capacity_kw: float, efficiency: float, export_tariff: float) -> dict:
    """
    rows: result of align_forecast_data. Energies are in kWh and amounts in dollars.

    The balance is made for each hour: energy produced at noon cannot be used at night.
    """
    generated = rows["generation_kw"] * scale_to(capacity_kw) * efficiency
    consumed, price = rows["consumption_kwh"], rows["cost_per_kwh"]
    self_consumed = generated.clip(upper=consumed)
    exported = generated - self_consumed
    imported = consumed - self_consumed

    cost_without_solar = (consumed * price).sum()
    export_revenue = exported.sum() * export_tariff
    cost_with_solar = (imported * price).sum() - export_revenue
    return {
        "generated_kwh": generated.sum(),
        "consumed_kwh": consumed.sum(),
        "self_consumed_kwh": self_consumed.sum(),
        "exported_kwh": exported.sum(),
        "imported_kwh": imported.sum(),
        "average_price": price.mean(),
        "cost_without_solar": cost_without_solar,
        "cost_with_solar": cost_with_solar,
        "export_revenue": export_revenue,
        "savings": cost_without_solar - cost_with_solar,
    }
