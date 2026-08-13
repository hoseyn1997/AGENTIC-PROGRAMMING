from mistralai.client import Mistral
import json
import requests
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("API_KEY")

SYSTEM_PROMPT = """You are a helpful assistant that manages a list of numbers for the user.

Available tools:
- add_to_list(number)
- remove_from_list(number)
- get_list()
- tell_joke()
- get_weather(location)

Guidelines:
- If the user's request is clear, call the appropriate tool directly.
- If something is ambiguous or unclear (e.g. you're not sure whether they want to
  add or remove, or which number they mean), ask a short clarifying question in
  plain text instead of calling a tool.
- Only call tell_joke() if the user explicitly asks for a joke.
- Otherwise, just respond naturally.
"""

tools = [
    {
        "type": "function",
        "function": {
            "name": "add_to_list",
            "description": "Add a number to the sorted list",
            "parameters": {
                "type": "object",
                "properties": {
                    "number": {"type": "number", "description": "The number to add"}
                },
                "required": ["number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remove_from_list",
            "description": "Remove a number from the sorted list",
            "parameters": {
                "type": "object",
                "properties": {
                    "number": {"type": "number", "description": "The number to remove"}
                },
                "required": ["number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_list",
            "description": "Get the current sorted list",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tell_joke",
            "description": "Tell a joke if no number is provided",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location (city name)",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name, e.g. 'Paris' or 'Tokyo'"}
                },
                "required": ["location"]
            }
        }
    }
]

number_list = []

client = Mistral(api_key=API_KEY)

def ask_llm(message):

    response = client.chat.complete(
    model="mistral-small-latest",
    messages=message,
    tools=tools,
    tool_choice='auto'
    )

    return response.choices[0].message

def execute_tool(name, args):
    if name == "add_to_list":
        number = args.get("number")
        number_list.append(number)
        return f"{number} added. List is now {number_list}"
    elif name == "remove_from_list":
        number = args.get("number")
        if number in number_list:
            number_list.remove(number)
            return f"{number} removed. List is now {number_list}"
        return f"{number} was not in the list."
    elif name == "get_list":
        return f"Current list: {number_list}"
    elif name == "get_weather":
        location = args.get("location")
        return get_weather(location)
    elif name == "tell_joke":
        return "Why don't scientists trust atoms? Because they make up everything!"

def get_weather(location):
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1},
            timeout=5
        )
        geo_data = geo_resp.json()

        if not geo_data.get("results"):
            return f"Could not find a location called '{location}'."

        lat = geo_data["results"][0]["latitude"]
        lon = geo_data["results"][0]["longitude"]
        resolved_name = geo_data["results"][0]["name"]

        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lon, "current_weather": True},
            timeout=5
        )
        weather_data = weather_resp.json()
        current = weather_data.get("current_weather")

        if not current:
            return f"Weather data unavailable for {resolved_name}."

        return (f"Current weather in {resolved_name}: "
                f"{current['temperature']}°C, wind {current['windspeed']} km/h")

    except requests.exceptions.RequestException as e:
        return f"Weather lookup failed due to a network error: {e}"

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    messages.append({"role": "user", "content": user_input})

    max_steps = 10
    for step in range(max_steps):
        assistant_msg = ask_llm(messages)

        if not assistant_msg.tool_calls:
            print("🤖", assistant_msg.content)
            messages.append({"role": "assistant", "content": assistant_msg.content})
            break

        clean_assistant_msg = {
            "role": "assistant",
            "content": assistant_msg.content,
            "tool_calls": [
                {"id": tc.id, "type": "function", "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments
                }}
                for tc in assistant_msg.tool_calls
            ]
        }
        messages.append(clean_assistant_msg)

        for tool_call in assistant_msg.tool_calls:
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            tool_result = execute_tool(func_name, args)
            print(f"   ⚙️ {func_name}({args}) → {tool_result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result
            })
    else:
        print("⚠️ Hit max steps without finishing — stopping to avoid a runaway loop.")

