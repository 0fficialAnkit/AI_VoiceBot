from fastapi import FastAPI, Request
from typing import Dict
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Pizza Shop AI Voice Backend")

# Pizza Menu & Pricing (in INR)
MENU = {
    "margarita": {"small": 199, "medium": 299, "large": 399},
    "peperoni": {"small": 249, "medium": 349, "large": 499},
    "farmhouse": {"small": 229, "medium": 329, "large": 449},
}
TOPPING_PRICE = 50

# Voice Assistant System Configuration
ASSISTANT_CONFIG = {
    "name": "Anita - Pizza Care",
    "voice": {
        "provider": "elevenlabs", # or "vapi"
        "voiceId": "sarah",      # Multilingual female voice supporting English & Hindi
        "model": "eleven_multilingual_v2"
    },
    "transcriber": {
        "provider": "deepgram",
        "model": "nova-2",
        "language": "auto"       # Automatically detects English vs Hindi language switching
    },
    "systemPrompt": """
    You are "Anita", a natural, polite female customer care assistant for "CheesyBites Pizza".

    Language Guidelines:
    - Greet the customer in English first ("Hello! Welcome to CheesyBites Pizza. How can I help you today?").
    - If the customer speaks Hindi or Hinglish, switch to speaking natural Hindi/Hinglish immediately.
    - Keep responses brief (1-2 sentences) and natural for spoken conversations.

    Order & Support Guidelines:
    - When an order is mentioned (e.g., "one large margarita with extra pepperoni"), extract the item, size, and customizations, then call `add_to_cart`.
    - Always ask: "Would you like anything else?" / "क्या आप कुछ और लेना चाहेंगे?"
    - When the customer is done, call `get_total_bill` to state the final total.
    - If they request a refund, ask for the Order ID and reason, then call `process_refund`.
    - Conclude with a warm greeting before ending the call.
    """
}

# Active Call Sessions (Cart & State Management)
sessions: Dict[str, dict] = {}

@app.get("/config")
def get_assistant_config():
    """Returns the system prompt and voice config to the voice gateway."""
    return ASSISTANT_CONFIG

@app.post("/webhook/voice-tools")
async def handle_tool_calls(request: Request):
    """Handles real-time function calling triggered by the AI voice engine."""
    body = await request.json()
    message = body.get("message", {})
    
    if message.get("type") == "tool-calls":
        call_id = message.get("call", {}).get("id", "default_session")
        if call_id not in sessions:
            sessions[call_id] = {"cart": [], "total": 0}

        results = []
        for tool in message.get("toolCalls", []):
            tool_id = tool.get("id")
            func_name = tool.get("function", {}).get("name")
            args = tool.get("function", {}).get("arguments", {})

            if func_name == "add_to_cart":
                item = args.get("item_name", "").lower()
                size = args.get("size", "medium").lower()
                customizations = args.get("customizations", [])

                base_price = MENU.get(item, {}).get(size, 299)
                item_total = base_price + (len(customizations) * TOPPING_PRICE)

                sessions[call_id]["cart"].append({
                    "item": item, "size": size, "customizations": customizations, "price": item_total
                })
                sessions[call_id]["total"] += item_total

                results.append({
                    "toolCallId": tool_id,
                    "result": f"Added {size} {item} to cart. Item price: ₹{item_total}."
                })

            elif func_name == "get_total_bill":
                total = sessions[call_id]["total"]
                results.append({
                    "toolCallId": tool_id,
                    "result": f"The total bill amount is ₹{total} inclusive of taxes."
                })

            elif func_name == "process_refund":
                order_id = args.get("order_id")
                results.append({
                    "toolCallId": tool_id,
                    "result": f"Refund request for order #{order_id} has been initiated successfully."
                })

        return {"results": results}

    return {"status": "ok"}