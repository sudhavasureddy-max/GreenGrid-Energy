
import os
import requests

from pathlib import Path
from dotenv import load_dotenv

base_dir = Path(__file__).resolve().parents[1]
load_dotenv(base_dir / ".env")

api_key = os.getenv("OPENWEATHERMAP_API_KEY")

if not api_key:
    raise ValueError("OpenWeatherMap API key not found in .env file")

url = "https://api.openweathermap.org/data/2.5/weather"

params = {
    "q": "Hyderabad,IN",
    "appid": api_key,
    "units": "metric"
}

response = requests.get(url, params=params, timeout=20)

if response.status_code != 200:
    print("API request failed!")
    print("Status code:", response.status_code)
    print("Response:", response.text)
else:
    weather = response.json()

    print("Weather API connected successfully!")
    print("City:", weather["name"])
    print("Temperature:", weather["main"]["temp"], "°C")
    print("Cloud cover:", weather["clouds"]["all"], "%")
    print("Humidity:", weather["main"]["humidity"], "%")
