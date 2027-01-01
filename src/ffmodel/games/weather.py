"""Kickoff wind forecasts for outdoor NFL stadiums (National Weather Service, no key needed)."""

import pandas as pd
import requests

# Home stadiums that are always open to the weather. Domes and retractable roofs are left out.
OUTDOOR_STADIUMS = {
    "BAL": (39.278, -76.623), "BUF": (42.774, -78.787), "CAR": (35.226, -80.853), "CHI": (41.862, -87.617),
    "CIN": (39.095, -84.516), "CLE": (41.506, -81.699), "DEN": (39.744, -105.020), "GB": (44.501, -88.062),
    "JAX": (30.324, -81.637), "KC": (39.049, -94.484), "MIA": (25.958, -80.239), "NE": (42.091, -71.264),
    "NYG": (40.814, -74.074), "NYJ": (40.814, -74.074), "PHI": (39.901, -75.168), "PIT": (40.447, -80.016),
    "SEA": (47.595, -122.332), "SF": (37.403, -121.970), "TB": (27.976, -82.503), "TEN": (36.166, -86.771),
    "WAS": (38.908, -76.865),
}


NWS = "https://api.weather.gov"
HEADERS = {"User-Agent": "football-wind-check"}


def kickoff_wind(team: str, kickoff: pd.Timestamp) -> float:
    """Forecast wind (mph) at kickoff, or NaN for a roofed stadium, a far-off date or a failed lookup."""
    if team not in OUTDOOR_STADIUMS:
        return float("nan")
    latitude, longitude = OUTDOOR_STADIUMS[team]
    try:
        point = requests.get(f"{NWS}/points/{latitude},{longitude}", headers=HEADERS, timeout=20)
        point.raise_for_status()
        forecast = requests.get(point.json()["properties"]["forecastHourly"], headers=HEADERS, timeout=20)
        forecast.raise_for_status()
    except requests.exceptions.RequestException as error:
        print(f"No wind forecast for {team}: {error}")
        return float("nan")
    for hour in forecast.json()["properties"]["periods"]:
        if pd.Timestamp(hour["startTime"]) <= kickoff < pd.Timestamp(hour["endTime"]):
            return float(hour["windSpeed"].split()[-2])  # "8 mph", or the top of "10 to 15 mph"
    return float("nan")
