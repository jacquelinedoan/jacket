import json
from datetime import datetime

import anthropic
import httpx
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse

app = FastAPI()
client = anthropic.Anthropic()

TORONTO_LAT = 43.7001
TORONTO_LON = -79.4163

weather_tools = [
    {
        "name": "get_weather",
        "description": (
            "Get the current weather conditions in Toronto, Canada, "
            "including temperature, feels-like temperature, wind speed, "
            "precipitation, and a weather code."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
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


def _strip_json(text: str) -> str:
    return text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()


def run_weather_agent() -> dict:
    """Fetches live conditions and forms an initial jacket assessment."""
    messages = [
        {
            "role": "user",
            "content": (
                "Check the current weather in Toronto right now. "
                "Return a JSON object with these exact fields: "
                "initial_recommendation (string: YES or NO), "
                "temperature_c (number), feels_like_c (number), "
                "wind_speed_kmh (number), precipitation_mm (number), "
                "rain_chance_pct (number or null), temp_high_c (number), temp_low_c (number), "
                "weather_summary (one sentence describing conditions), "
                "weather_emoji (pick one: ☀️ 🌤️ ⛅ 🌥️ 🌦️ 🌧️ ⛈️ 🌨️ ❄️ 🌬️). "
                "Respond with ONLY the JSON object."
            ),
        }
    ]

    raw_weather = None
    while True:
        response = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=512,
            tools=weather_tools,
            messages=messages,
        )

        if response.stop_reason == "tool_use":
            tool_block = next(b for b in response.content if b.type == "tool_use")
            raw_weather = fetch_toronto_weather()
            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_block.id,
                            "content": json.dumps(raw_weather),
                        }
                    ],
                }
            )
        else:
            text = next(b.text for b in response.content if b.type == "text")
            result = json.loads(_strip_json(text))
            return result


def run_time_agent(user_input: str) -> dict:
    """Interprets the user's free-text description of time spent outside."""
    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=256,
        messages=[
            {
                "role": "user",
                "content": (
                    f"The user said they will be outside for: '{user_input}'\n\n"
                    "Interpret this and return a JSON object with these exact fields: "
                    "minutes_outside (integer best estimate), "
                    "category (one of: brief, moderate, extended — "
                    "brief = under 15 min, moderate = 15–60 min, extended = over 60 min), "
                    "interpreted_as (short human-readable string like '5 minutes' or 'about 2 hours'). "
                    "Respond with ONLY the JSON object."
                ),
            }
        ],
    )
    return json.loads(_strip_json(response.content[0].text))


def run_orchestrator(weather: dict, time_assessment: dict) -> dict:
    """Makes the final jacket recommendation from weather + time-outside data."""
    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are the final decision-maker for whether someone should wear a jacket today in Toronto.\n\n"
                    f"WEATHER AGENT REPORT:\n{json.dumps(weather, indent=2)}\n\n"
                    f"TIME OUTSIDE AGENT REPORT:\n{json.dumps(time_assessment, indent=2)}\n\n"
                    "Guidelines:\n"
                    "- Brief exposure (under 15 min): only recommend a jacket if it's very cold (<5°C feels-like) or raining.\n"
                    "- Moderate exposure (15–60 min): recommend a jacket if it's below 15°C feels-like, windy, or any chance of rain.\n"
                    "- Extended exposure (over 60 min): be conservative — recommend a jacket unless it's genuinely warm and dry.\n\n"
                    "Return a JSON object with these exact fields: "
                    "final_verdict (string: YES or NO), "
                    "confidence (string: high, medium, or low), "
                    "reasoning (string: 2-3 sentences referencing both the weather conditions and time outside, "
                    "explaining exactly why you made this call). "
                    "Respond with ONLY the JSON object."
                ),
            }
        ],
    )
    return json.loads(_strip_json(response.content[0].text))


FORM_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
  <meta name="apple-mobile-web-app-title" content="Jacket?">
  <title>Should I Wear a Jacket?</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      background: linear-gradient(160deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
      min-height: 100svh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: env(safe-area-inset-top, 20px) 20px env(safe-area-inset-bottom, 20px);
    }
    .card {
      background: rgba(255,255,255,0.97);
      border-radius: 28px;
      padding: 40px 28px 32px;
      max-width: 380px;
      width: 100%;
      box-shadow: 0 24px 80px rgba(0,0,0,0.35);
      text-align: center;
    }
    .icon { font-size: 64px; margin-bottom: 16px; }
    h1 { font-size: 22px; font-weight: 700; color: #1a1a2e; margin-bottom: 8px; }
    .subtitle { font-size: 14px; color: #888; margin-bottom: 32px; line-height: 1.5; }
    label { display: block; font-size: 13px; font-weight: 600; color: #555; text-align: left; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.6px; }
    input[type="text"] {
      width: 100%;
      padding: 16px;
      border: 2px solid #e8e8e8;
      border-radius: 14px;
      font-size: 16px;
      color: #222;
      outline: none;
      transition: border-color 0.15s;
      margin-bottom: 20px;
      font-family: inherit;
    }
    input[type="text"]:focus { border-color: #0f3460; }
    input[type="text"]::placeholder { color: #bbb; }
    button {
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
      font-family: inherit;
    }
    button:active { opacity: 0.75; }
    .hint { font-size: 12px; color: #bbb; margin-top: 16px; line-height: 1.5; }
  </style>
</head>
<body>
  <div class="card">
    <div class="icon">🧥</div>
    <h1>Should I Wear a Jacket?</h1>
    <p class="subtitle">Toronto weather checked live.<br>Tell me your plans and I'll decide.</p>
    <form method="POST" action="/recommend">
      <label for="time_outside">How long will you be outside today?</label>
      <input type="text" id="time_outside" name="time_outside"
             placeholder="e.g. just 5 minutes, about an hour…" required autofocus>
      <button type="submit">Check the weather ✦</button>
    </form>
    <p class="hint">Add to home screen for quick morning access</p>
  </div>
</body>
</html>"""


def build_result_html(weather: dict, time_assessment: dict, orchestrator: dict) -> str:
    wear = orchestrator["final_verdict"].strip().upper() == "YES"
    verdict_color = "#2a7a4f" if wear else "#c0392b"
    verdict_text = "Wear a Jacket" if wear else "No Jacket Needed"
    outfit_emoji = "🧥" if wear else "👕"
    confidence_color = {"high": "#2a7a4f", "medium": "#b8860b", "low": "#c0392b"}.get(
        orchestrator.get("confidence", "medium").lower(), "#888"
    )

    rain = f"{weather.get('rain_chance_pct')}%" if weather.get("rain_chance_pct") is not None else "—"
    temp_range = (
        f"{weather.get('temp_low_c')}° / {weather.get('temp_high_c')}°"
        if weather.get("temp_low_c") is not None
        else "—"
    )
    now = datetime.now().strftime("%A, %B %d · %I:%M %p")
    weather_emoji = weather.get("weather_emoji", "🌡️")
    confidence = orchestrator.get("confidence", "medium").capitalize()

    return f"""<!DOCTYPE html>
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
      background: rgba(255,255,255,0.97);
      border-radius: 28px;
      padding: 36px 28px 28px;
      max-width: 380px;
      width: 100%;
      box-shadow: 0 24px 80px rgba(0,0,0,0.35);
    }}
    .header {{ text-align: center; margin-bottom: 24px; }}
    .weather-icon {{ font-size: 56px; line-height: 1; margin-bottom: 12px; }}
    .outfit-icon {{ font-size: 72px; line-height: 1; display: block; margin-bottom: 10px; }}
    .verdict {{ font-size: 26px; font-weight: 700; color: {verdict_color}; margin-bottom: 4px; }}
    .location-time {{ font-size: 13px; color: #999; letter-spacing: 0.3px; }}
    .divider {{ height: 1px; background: #f0f0f0; margin: 20px 0; }}
    .section-label {{
      font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.8px;
      color: #aaa; font-weight: 600; margin-bottom: 8px;
    }}
    .reasoning {{
      font-size: 15px; line-height: 1.7; color: #333;
      background: #f8f9fa; border-radius: 14px; padding: 16px;
      margin-bottom: 12px;
    }}
    .confidence-badge {{
      display: inline-block;
      font-size: 11px; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.8px; padding: 4px 10px;
      border-radius: 20px; color: white;
      background: {confidence_color};
      margin-bottom: 20px;
    }}
    .time-pill {{
      display: inline-block;
      font-size: 13px; color: #555;
      background: #f0f0f0; border-radius: 20px;
      padding: 5px 12px; margin-bottom: 20px;
    }}
    .stats {{
      display: grid; grid-template-columns: 1fr 1fr;
      gap: 10px; margin-bottom: 20px;
    }}
    .stat {{
      background: #f8f9fa; border-radius: 14px;
      padding: 14px 12px; text-align: center;
    }}
    .stat-label {{
      font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.8px;
      color: #aaa; margin-bottom: 5px; font-weight: 600;
    }}
    .stat-value {{ font-size: 20px; font-weight: 700; color: #222; }}
    .actions {{ display: flex; gap: 10px; }}
    .btn {{
      flex: 1; padding: 15px; border: none; border-radius: 16px;
      font-size: 15px; font-weight: 600; cursor: pointer;
      letter-spacing: 0.3px; font-family: inherit; transition: opacity 0.15s;
    }}
    .btn:active {{ opacity: 0.7; }}
    .btn-primary {{
      background: linear-gradient(135deg, #1a1a2e, #0f3460); color: white;
    }}
    .btn-secondary {{
      background: #f0f0f0; color: #555;
    }}
    .hint {{
      text-align: center; font-size: 12px; color: #bbb;
      margin-top: 14px; line-height: 1.5;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="weather-icon">{weather_emoji}</div>
      <span class="outfit-icon">{outfit_emoji}</span>
      <div class="verdict">{verdict_text}</div>
      <div class="location-time">Toronto · {now}</div>
    </div>

    <div class="divider"></div>

    <div class="section-label">Reasoning</div>
    <div class="reasoning">{orchestrator.get("reasoning", "")}</div>
    <div>
      <span class="confidence-badge">{confidence} confidence</span>
      &nbsp;
      <span class="time-pill">⏱ {time_assessment.get("interpreted_as", "—")} outside</span>
    </div>

    <div class="section-label">Weather Details</div>
    <div class="stats">
      <div class="stat">
        <div class="stat-label">Temp</div>
        <div class="stat-value">{weather.get("temperature_c")}°C</div>
      </div>
      <div class="stat">
        <div class="stat-label">Feels Like</div>
        <div class="stat-value">{weather.get("feels_like_c")}°C</div>
      </div>
      <div class="stat">
        <div class="stat-label">Wind</div>
        <div class="stat-value">{weather.get("wind_speed_kmh")} km/h</div>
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
        <div class="stat-value">{weather.get("precipitation_mm")} mm</div>
      </div>
    </div>

    <div class="actions">
      <button class="btn btn-secondary" onclick="window.location.href='/'">← Back</button>
      <button class="btn btn-primary" onclick="window.location.reload()">🔄 Refresh</button>
    </div>
    <p class="hint">Add to home screen for quick morning access</p>
  </div>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return FORM_HTML


@app.post("/recommend", response_class=HTMLResponse)
async def recommend(time_outside: str = Form(...)):
    weather = run_weather_agent()
    time_assessment = run_time_agent(time_outside)
    orchestrator = run_orchestrator(weather, time_assessment)
    return build_result_html(weather, time_assessment, orchestrator)
