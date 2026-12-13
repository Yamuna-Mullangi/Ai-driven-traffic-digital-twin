"""Weather-aware HBEFA3 emission calculator for Eclipse SUMO + TraCI telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class WeatherProfile:
    condition: str
    label: str
    precipitation_mm_h: float
    visibility_m: float
    temperature_c: float
    humidity_pct: float
    wind_speed_ms: float
    speed_limit_factor: float
    decel_factor: float
    headway_factor: float
    emission_factor: float
    sigma: float
    weather_code: float

    def to_frontend_dict(self) -> Dict[str, Any]:
        return {
            "condition": self.condition,
            "label": self.label,
            "precipitationMmH": self.precipitation_mm_h,
            "visibilityMeters": self.visibility_m,
            "temperatureC": self.temperature_c,
            "humidityPct": self.humidity_pct,
            "windSpeedMs": self.wind_speed_ms,
            "speedLimitFactor": self.speed_limit_factor,
            "decelFactor": self.decel_factor,
            "headwayFactor": self.headway_factor,
            "emissionFactor": self.emission_factor,
        }


WEATHER_PROFILES: Dict[str, WeatherProfile] = {
    "clear": WeatherProfile(
        condition="clear",
        label="Clear Dry Conditions",
        precipitation_mm_h=0.0,
        visibility_m=10000.0,
        temperature_c=22.4,
        humidity_pct=48.0,
        wind_speed_ms=2.1,
        speed_limit_factor=1.0,
        decel_factor=1.0,
        headway_factor=1.0,
        emission_factor=1.0,
        sigma=0.5,
        weather_code=0.0,
    ),
    "rain": WeatherProfile(
        condition="rain",
        label="Heavy Rainfall (Wet Asphalt)",
        precipitation_mm_h=14.2,
        visibility_m=1800.0,
        temperature_c=16.8,
        humidity_pct=89.0,
        wind_speed_ms=7.4,
        speed_limit_factor=0.78,
        decel_factor=0.72,
        headway_factor=1.32,
        emission_factor=1.14,
        sigma=0.68,
        weather_code=0.5,
    ),
    "fog": WeatherProfile(
        condition="fog",
        label="Dense Fog (Low Visibility)",
        precipitation_mm_h=0.4,
        visibility_m=160.0,
        temperature_c=11.5,
        humidity_pct=97.0,
        wind_speed_ms=1.2,
        speed_limit_factor=0.62,
        decel_factor=0.80,
        headway_factor=1.45,
        emission_factor=1.08,
        sigma=0.75,
        weather_code=1.0,
    ),
}


def get_weather_profile(weather: str) -> WeatherProfile:
    return WEATHER_PROFILES.get(weather, WEATHER_PROFILES["clear"])


class EmissionCalculator:
    """Aggregates instantaneous and cumulative HBEFA3 emissions from TraCI vehicle readings."""

    def __init__(self) -> None:
        self.cumulative_co2_kg = 0.0
        self.cumulative_fuel_l = 0.0
        self.cumulative_nox_g = 0.0
        self.cumulative_pmx_mg = 0.0

    def reset(self) -> None:
        self.cumulative_co2_kg = 0.0
        self.cumulative_fuel_l = 0.0
        self.cumulative_nox_g = 0.0
        self.cumulative_pmx_mg = 0.0

    def step_from_vehicles(
        self,
        veh_rows: List[Dict[str, float]],
        dt: float,
        weather: str,
    ) -> tuple[Dict[str, float], Dict[str, tuple[float, float]]]:
        """Aggregates HBEFA3 emissions from pre-fetched vehicle telemetry dicts."""
        profile = get_weather_profile(weather)
        em_factor = profile.emission_factor

        co2_gps_total = 0.0
        fuel_mlps_total = 0.0
        nox_mgps_total = 0.0
        co_mgps_total = 0.0
        hc_mgps_total = 0.0
        pmx_mgps_total = 0.0
        idle_count = 0
        per_vehicle: Dict[str, tuple[float, float]] = {}

        for row in veh_rows:
            vid = str(row["id"])
            co2_gps = (float(row["co2_mgps"]) / 1000.0) * em_factor
            fuel_mlps = (float(row["fuel_mgps"]) / 740.0) * em_factor
            nox_mgps = float(row["nox_mgps"]) * em_factor
            co_mgps = float(row["co_mgps"]) * em_factor
            hc_mgps = float(row["hc_mgps"]) * em_factor
            pmx_mgps = float(row["pmx_mgps"]) * em_factor

            if float(row["speed"]) < 1.2:
                idle_count += 1

            co2_gps_total += co2_gps
            fuel_mlps_total += fuel_mlps
            nox_mgps_total += nox_mgps
            co_mgps_total += co_mgps
            hc_mgps_total += hc_mgps
            pmx_mgps_total += pmx_mgps
            per_vehicle[vid] = (co2_gps, fuel_mlps)

        self.cumulative_co2_kg += (co2_gps_total * dt) / 1000.0
        self.cumulative_fuel_l += (fuel_mlps_total * dt) / 1000.0
        self.cumulative_nox_g += (nox_mgps_total * dt) / 1000.0
        self.cumulative_pmx_mg += pmx_mgps_total * dt
        idle_ratio = (idle_count / len(veh_rows) * 100.0) if veh_rows else 0.0

        snapshot = {
            "co2RateGps": round(co2_gps_total, 2),
            "fuelRateMlps": round(fuel_mlps_total, 2),
            "noxRateMgps": round(nox_mgps_total, 1),
            "coRateMgps": round(co_mgps_total, 1),
            "hcRateMgps": round(hc_mgps_total, 1),
            "pmxRateMgps": round(pmx_mgps_total, 2),
            "cumulativeCo2Kg": round(self.cumulative_co2_kg, 4),
            "cumulativeFuelL": round(self.cumulative_fuel_l, 4),
            "cumulativeNoxG": round(self.cumulative_nox_g, 4),
            "cumulativePmxMg": round(self.cumulative_pmx_mg, 4),
            "idleVehicleRatio": round(idle_ratio, 1),
        }
        return snapshot, per_vehicle

    def step_from_traci(
        self,
        traci_mod: Any,
        veh_ids: List[str],
        dt: float,
        weather: str,
    ) -> tuple[Dict[str, float], Dict[str, tuple[float, float]]]:
        """Legacy per-vehicle TraCI fetch wrapper around step_from_vehicles."""
        rows = [
            {
                "id": vid,
                "speed": float(traci_mod.vehicle.getSpeed(vid)),
                "co2_mgps": float(traci_mod.vehicle.getCO2Emission(vid)),
                "fuel_mgps": float(traci_mod.vehicle.getFuelConsumption(vid)),
                "nox_mgps": float(traci_mod.vehicle.getNOxEmission(vid)),
                "co_mgps": float(traci_mod.vehicle.getCOEmission(vid)),
                "hc_mgps": float(traci_mod.vehicle.getHCEmission(vid)),
                "pmx_mgps": float(traci_mod.vehicle.getPMxEmission(vid)),
            }
            for vid in veh_ids
        ]
        return self.step_from_vehicles(rows, dt, weather)
