import asyncio
import websockets
import json
import re
import os
from vosk import Model, KaldiRecognizer

RATE = 16000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "vosk-model-small-hi-0.22")

LOW_EFFORT_UTTERANCES = {"huh", "uh", "um", "erm", "hmm", "he's", "but", "the"}

vosk_model = Model(MODEL_PATH)

def clean_response(text):
    text = text.replace('’', "'").replace('`', "'").replace("''", "'")
    text = re.sub(r'[\U0001F000-\U0001FFFF]+', '', text)
    text = re.sub(r"[\*]+", '', text)
    text = re.sub(r"\(.*?\)", '', text)
    text = re.sub(r"<.*?>", '', text)
    text = text.replace('\n', ' ').strip()
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'\s+([.?!])', r'\1', text)
    text = re.sub(r"(\w+)\s*'\s*(\w+)", r"\1'\2", text)
    text = re.sub(r'([.!?])([^\s])', r'\1 \2', text)
    return text

async def process_connection(websocket):
    recognizer = KaldiRecognizer(vosk_model, RATE)
    session_config = None

    async for message in websocket:

        # ---- CONFIG ----
        if isinstance(message, str):
            try:
                data = json.loads(message)
                if data.get("type") == "config_sync":
                    session_config = data.get("config", {})
                    print("[Server] Config synced")
            except:
                continue
            continue

        # ---- AUDIO ----
        if not isinstance(message, bytes):
            continue

        if session_config is None:
            continue

        if recognizer.AcceptWaveform(message):
            result = json.loads(recognizer.Result())
            user_text = result.get("text", "").strip()

            if not user_text:
                continue

            cleaned = user_text.lower().strip(".,!? ")
            if cleaned in LOW_EFFORT_UTTERANCES:
                recognizer = KaldiRecognizer(vosk_model, RATE)
                continue

            user_text = clean_response(user_text)

            print(f"[Hindi STT]: {user_text}")

            await websocket.send(user_text)
            await websocket.send("__END__")

async def main():
    print("[Server] Running on ws://0.0.0.0:8765")
    async with websockets.serve(process_connection, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
