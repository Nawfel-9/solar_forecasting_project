"""Simulates the hourly power of a solar plant from weather data, with pvlib.

    python scripts/build_generation_data.py

Reads raw_data.generation_csv and writes energy_generated.csv in data/preprocessed/.
"""
import sys
from pathlib import Path

import pandas as pd
import pvlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.config_loader import CONFIG, PREPARED, ROOT
from utils.preprocessing import add_cyclical_time_features


def estimate_hourly_dc_power(weather: pd.DataFrame, plant: dict) -> pd.Series:
    """
    Power in watts, before the losses of the inverter and wiring.

    weather: GHI, DNI, DHI (W/m²) and Temperature (°C) for each hour.
    plant: the generation_estimation section of config.yaml.
    """
    sun = pvlib.solarposition.get_solarposition(weather.index, plant["latitude"], plant["longitude"])
    light = pvlib.irradiance.get_total_irradiance(
        surface_tilt=plant["surface_tilt"],
        surface_azimuth=180,  # facing south
        solar_zenith=sun["zenith"],
        solar_azimuth=sun["azimuth"],
        dni=weather["DNI"],
        ghi=weather["GHI"],
        dhi=weather["DHI"],
        albedo=plant["albedo"],
    )["poa_global"].fillna(0)
    # Hot panels produce less. The wind is not in the data, so it is taken as 1 m/s.
    cell = pvlib.temperature.sapm_cell(light, weather["Temperature"], wind_speed=1, a=-3.56, b=-0.075, deltaT=3)
    power = pvlib.pvsystem.pvwatts_dc(light, cell, plant["system_pdc0_watts"], plant["temp_coeff_pdc"])
    return power.fillna(0).clip(lower=0)


def main():
    weather = pd.read_csv(ROOT / CONFIG["raw_data"]["generation_csv"])
    dates = [column for column in ("Year", "Month", "Day", "Hour", "Minute") if column in weather]
    weather.index = pd.DatetimeIndex(pd.to_datetime(weather[dates]), name="datetime")
    power = estimate_hourly_dc_power(weather, CONFIG["generation_estimation"])
    table = add_cyclical_time_features(power.to_frame("Generated Energy (W)"))
    PREPARED.mkdir(parents=True, exist_ok=True)
    table.to_csv(PREPARED / "energy_generated.csv")
    print(f"energy_generated.csv: {len(table)} hours")


if __name__ == "__main__":
    main()
