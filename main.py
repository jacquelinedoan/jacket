import json
import os
from datetime import datetime

import anthropic
import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI()
client = anthropic.Anthropic()

TORONTO_LAT = 43.7001
TORONTO_LON = -79.4163

tools = [
    {
        "name": "get_weather",
        "description": (
            "Get the current weather conditions in Toronto, Canada, "
            "including temperature, feels-like temperature, wind speed, "
            "precipitation, and a weather code."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    }
]


def fetch_toronto_weather() -> dict:
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={TORONTO_LAT}&longitude={TORONTO_LON}"
        "&current=temperature_2m,apparent_temperature,precipitation,"
        "windspeed_10m,weathercode,rain,snowfall,is_day"
        "&daily=precipitation_probability_max,temperature_2m_max,temperature_2m_min"
        "&timezone=America%2FToronto&forecast_days=1"
    )
    with httpx.Client(timeout=10) as http:
        resp = http.get(url)
        resp.raise_for_status()
        return resp.json()


def get_jacket_recommendation() -> dict:
    messages = [
        {
            "role": "user",
            "content": (
                "Check the current weather in Toronto right now. "
                "Based on the conditions, give me a clear YES or NO: should I wear a jacket today? "
                "Start your response with 'YES, wear a jacket' or 'NO, no jacket needed', "
                "then give a single sentence explaining the key reason (temperature, rain, wind, etc.). "
                "Also pick one weather emoji that best describes today: ☀️ 🌤️ ⛅ 🌥️ 🌦️ 🌧️ ⛈️ 🌨️ ❄️ 🌬️"
            ),
        }
    ]

    weather_data = None

    while True:
        response = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=512,
            tools=tools,
            messages=messages,
        )

        if response.stop_reason == "tool_use":
            tool_block = next(b for b in response.content if b.type == "tool_use")
            weather_data = fetch_toronto_weather()

            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_block.id,
                            "content": json.dumps(weather_data),
                        }
                    ],
                }
            )
        else:
            text = next(b.text for b in response.content if b.type == "text")
            current = weather_data.get("current", {}) if weather_data else {}
            daily = weather_data.get("daily", {}) if weather_data else {}
            return {
                "recommendation": text,
                "wear_jacket": "yes, wear" in text.lower(),
                "temperature": current.get("temperature_2m"),
                "feels_like": current.get("apparent_temperature"),
                "wind_speed": current.get("windspeed_10m"),
                "precipitation": current.get("precipitation", 0),
                "rain_chance": (daily.get("precipitation_probability_max") or [None])[0],
                "temp_high": (daily.get("temperature_2m_max") or [None])[0],
                "temp_low": (daily.get("temperature_2m_min") or [None])[0],
                "time": datetime.now().strftime("%A, %B %d · %I:%M %p"),
            }


@app.get("/", response_class=HTMLResponse)
async def index():
    data = get_jacket_recommendation()
    wear = data["wear_jacket"]
    verdict_color = "#2a7a4f" if wear else "#c0392b"
    verdict_text = "Wear a Jacket" if wear else "No Jacket Needed"
    outfit_emoji = "🧥" if wear else "👕"

    # Parse the weather emoji out of Claude's response if present
    weather_emojis = "☀️🌤️⛅🌥️🌦️🌧️⛈️🌨️❄️🌬️"
    found_emoji = next((c for c in data["recommendation"] if c in weather_emojis), "🌡️")

    rain = f"{data['rain_chance']}%" if data["rain_chance"] is not None else "—"
    temp_range = (
        f"{data['temp_low']}° / {data['temp_high']}°"
        if data["temp_low"] is not None
        else "—"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
  <meta name="apple-mobile-web-app-title" content="Jacket?">
  <title>Should I Wear a Jacket?</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      background: linear-gradient(160deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
      min-height: 100svh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: env(safe-area-inset-top, 20px) 20px env(safe-area-inset-bottom, 20px);
    }}

    .card {{
      background: rgba(255, 255, 255, 0.97);
      border-radius: 28px;
      padding: 36px 28px 28px;
      max-width: 380px;
      width: 100%;
      box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
    }}

    .header {{
      text-align: center;
      margin-bottom: 28px;
    }}

    .weather-icon {{
      font-size: 56px;
      line-height: 1;
      margin-bottom: 12px;
    }}

    .outfit-icon {{
      font-size: 72px;
      line-height: 1;
      display: block;
      margin-bottom: 10px;
    }}

    .verdict {{
      font-size: 26px;
      font-weight: 700;
      color: {verdict_color};
      margin-bottom: 4px;
    }}

    .location-time {{
      font-size: 13px;
      color: #999;
      letter-spacing: 0.3px;
    }}

    .divider {{
      height: 1px;
      background: #f0f0f0;
      margin: 20px 0;
    }}

    .explanation {{
      font-size: 15.5px;
      line-height: 1.65;
      color: #333;
      margin-bottom: 24px;
      background: #f8f9fa;
      border-radius: 14px;
      padding: 16px;
    }}

    .stats {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-bottom: 24px;
    }}

    .stat {{
      background: #f8f9fa;
      border-radius: 14px;
      padding: 14px 12px;
      text-align: center;
    }}

    .stat-label {{
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: #aaa;
      margin-bottom: 5px;
      font-weight: 600;
    }}

    .stat-value {{
      font-size: 20px;
      font-weight: 700;
      color: #222;
    }}

    .refresh {{
      width: 100%;
      padding: 16px;
      border: none;
      border-radius: 16px;
      background: linear-gradient(135deg, #1a1a2e, #0f3460);
      color: white;
      font-size: 16px;
      font-weight: 600;
      cursor: pointer;
      letter-spacing: 0.3px;
      transition: opacity 0.15s;
    }}

    .refresh:active {{ opacity: 0.7; }}

    .hint {{
      text-align: center;
      font-size: 12px;
      color: #bbb;
      margin-top: 14px;
      line-height: 1.5;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="weather-icon">{found_emoji}</div>
      <span class="outfit-icon">{outfit_emoji}</span>
      <div class="verdict">{verdict_text}</div>
      <div class="location-time">Toronto · {data["time"]}</div>
    </div>

    <div class="divider"></div>

    <div class="explanation">{data["recommendation"]}</div>

    <div class="stats">
      <div class="stat">
        <div class="stat-label">Temp</div>
        <div class="stat-value">{data["temperature"]}°C</div>
      </div>
      <div class="stat">
        <div class="stat-label">Feels Like</div>
        <div class="stat-value">{data["feels_like"]}°C</div>
      </div>
      <div class="stat">
        <div class="stat-label">Wind</div>
        <div class="stat-value">{data["wind_speed"]} km/h</div>
      </div>
      <div class="stat">
        <div class="stat-label">Rain Chance</div>
        <div class="stat-value">{rain}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Today's Range</div>
        <div class="stat-value" style="font-size:16px">{temp_range}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Precipitation</div>
        <div class="stat-value">{data["precipitation"]} mm</div>
      </div>
    </div>

    <button class="refresh" onclick="window.location.reload()">🔄 &nbsp;Refresh</button>

    <p class="hint">Add to home screen for quick morning access</p>
  </div>
</body>
</html>"""

    return html
