import { WeatherCondition, WeatherPhysics } from '../shared/types.ts';

/**
 * Physical weather parameterization grounded in FHWA Road Weather Management
 * empirical speed, headway, deceleration, and HBEFA3 rolling-resistance factors.
 */
export const WEATHER_PROFILES: Record<WeatherCondition, WeatherPhysics> = {
  clear: {
    condition: 'clear',
    label: 'Clear Dry Conditions',
    precipitationMmH: 0.0,
    visibilityMeters: 10000,
    temperatureC: 22.4,
    humidityPct: 48,
    windSpeedMs: 2.1,
    speedLimitFactor: 1.0,
    decelFactor: 1.0,
    headwayFactor: 1.0,
    emissionFactor: 1.0,
  },
  rain: {
    condition: 'rain',
    label: 'Heavy Rainfall (Wet Asphalt)',
    precipitationMmH: 14.2,
    visibilityMeters: 1800,
    temperatureC: 16.8,
    humidityPct: 89,
    windSpeedMs: 7.4,
    speedLimitFactor: 0.78,
    decelFactor: 0.72,
    headwayFactor: 1.32,
    emissionFactor: 1.14,
  },
  fog: {
    condition: 'fog',
    label: 'Dense Fog (Low Visibility)',
    precipitationMmH: 0.4,
    visibilityMeters: 160,
    temperatureC: 11.5,
    humidityPct: 97,
    windSpeedMs: 1.2,
    speedLimitFactor: 0.62,
    decelFactor: 0.80,
    headwayFactor: 1.45,
    emissionFactor: 1.08,
  },
};

export function getWeatherPhysics(condition: WeatherCondition): WeatherPhysics {
  return WEATHER_PROFILES[condition];
}
