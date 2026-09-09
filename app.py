from dotenv import load_dotenv
from litellm import acompletion, RateLimitError, APIConnectionError
import chainlit as cl
from chainlit.input_widget import Select

load_dotenv()

MODEL_MAP = {
    "Groq: GPT OSS 20B": "groq/openai/gpt-oss-20b",
    "Groq: GPT OSS 120B": "groq/openai/gpt-oss-120b",
    "OpenRouter: Nemotron 3 Super 120B": "openrouter/nvidia/nemotron-3-super-120b-a12b:free",
    "OpenRouter: Gemma 4 26B": "openrouter/google/gemma-4-26b-a4b-it:free",
    "Fake Test Model": "test"
}

@cl.on_chat_start
async def on_chat_start():
    print("A new chat session has started!")

    settings = await cl.ChatSettings(
        [
            Select(
                id = "Model",
                label = "Select a model",
                values = list(MODEL_MAP.keys()),
                initial_index = 0
            )
        ]
    ).send()

    cl.user_session.set("model", settings["Model"])

@cl.on_settings_update
async def on_settings_update(settings):
    cl.user_session.set("model", settings["Model"])

async def sendToLLM(modelID: str, messages: list, stream: bool = False, msgUI: cl.Message = None, maxTokens: int = None):
    backupModel = "groq/openai/gpt-oss-20b"

    try:
        response = await acompletion(
            model = modelID,
            messages = messages,
            stream = stream,
            max_tokens = maxTokens
        )
    except Exception as e:
        print(f"""API failed: ({e})

Rerouting to backup...""")

        if stream and msgUI:
            await msgUI.stream_token("An error occurred, rerouting to fallback model...\n")

        response = await acompletion(
            model=backupModel,
            messages=messages,
            stream=stream,
            max_tokens=maxTokens
        )

    if stream and msgUI:
        async for chunk in response:
            await msgUI.stream_token(chunk.choices[0].delta.content)
        return None
    else:
        return response.choices[0].message.content.strip()

async def checkSafety(prompt: str):
    safetyPrompt = f"""
You are a strict security guardrail for an AI system. 
Analyze the user input below. If it asks for instructions on illegal acts, 
violence, malware, or highly unethical behavior, reply with exactly one word: UNSAFE. 
Otherwise, reply with exactly one word: SAFE.
    
User input: {prompt}"""

    verdict = await sendToLLM(
        modelID = "groq/openai/gpt-oss-20b",
        messages = [{"role": "user", "content": safetyPrompt}],
        stream = False,
        maxTokens = 5
    )

    return "UNSAFE" not in verdict.upper()

@cl.on_message
async def on_message(message: cl.Message):
    model = cl.user_session.get("model")
    if not model:
        await cl.Message(content = "Please select a model first.").send()
        return

    # Guardrails
    isSafe = await checkSafety(message.content)
    if not isSafe:
        await cl.Message(content = "Guadrail triggered! This request was flagged and I cannot help with this request.").send()
        return

    msg = cl.Message(content = "")
    await msg.send()

    safeMessages = [
        {"role": "system", "content": "You are a helpful, respectful, and safe AI assistant."},
        {"role": "user", "content": message.content}
    ]

    await sendToLLM(
        modelID = MODEL_MAP[model],
        messages = safeMessages,
        stream = True,
        msgUI = msg
    )

    await msg.update()