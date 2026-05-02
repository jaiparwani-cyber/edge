import asyncio
import pyaudio
import json
import websockets
import tempfile
import os
import pygame
import numpy as np
import soxr

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from gtts import gTTS
from gpiozero import Button

# =========================
# 🧠 MODEL LOAD
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
NLLB_DIR = os.path.join(MODEL_DIR, "nllb")
NLLB_QUANT_PATH = os.path.join(MODEL_DIR, "nllb_quant", "nllb_quant.pt")

print("[NLLB] Loading...")
torch.backends.quantized.engine = "qnnpack"

tokenizer = AutoTokenizer.from_pretrained(NLLB_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_DIR)

model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

state_dict = torch.load(NLLB_QUANT_PATH, map_location="cpu")
model.load_state_dict(state_dict)

# =========================
# 🎛️ HARDWARE BUTTON (Toggle TTS)
# =========================
# Default to True (gTTS), False means espeak-ng
use_gtts = True

def toggle_tts():
    global use_gtts
    use_gtts = not use_gtts
    current_engine = "gTTS" if use_gtts else "espeak-ng"
    print(f"\n[Hardware] Button pressed! Switched TTS Engine to: {current_engine}\n")

# Initialize button on GPIO 16 with a 0.1s debounce
tts_button = Button(16, bounce_time=0.1)
tts_button.when_pressed = toggle_tts

# =========================
# 🎤 AUDIO PIPELINE (PyAudio Auto-Detect)
# =========================
TARGET_RATE = 16000
CHUNK = 4000

audio = pyaudio.PyAudio()

def get_working_stream():
    """Tries combinations of rates and channels until the hardware accepts one."""
    for rate in [48000, 44100, 16000]:
        for channels in [1, 2]:
            try:
                stream = audio.open(
                    format=pyaudio.paInt16,
                    channels=channels,
                    rate=rate,
                    input=True,
                    frames_per_buffer=CHUNK
                )
                print(f"\n✅ MIC CONNECTED: {rate} Hz, {channels} Channel(s)")
                return stream, rate, channels
            except Exception:
                continue
    
    print("\n❌ FATAL ERROR: Could not open mic.")
    print("If you recently used JACK, run 'killall jackd' in the terminal and try again.")
    os._exit(1)

# Initialize the stream with whatever settings the hardware actually supports
stream, RECORD_RATE, CHANNELS = get_working_stream()

async def send_audio(ws):
    loop = asyncio.get_event_loop()
    print("[Audio] Recording and streaming to server...")

    while True:
        # 1. Read raw PCM data
        data = await loop.run_in_executor(None, stream.read, CHUNK, False)
        
        # 2. Convert to numpy float array
        audio_data = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        
        # 3. Downmix stereo to mono if hardware forced 2 channels
        if CHANNELS == 2:
            audio_data = audio_data[::2]  # Keep only the left channel
            
        # 4. Downsample to 16000Hz if hardware forced a higher rate
        if RECORD_RATE != TARGET_RATE:
            audio_data = soxr.resample(audio_data, RECORD_RATE, TARGET_RATE)
        
        # 5. Convert back to int16 bytes and send
        clipped = np.clip(audio_data, -1.0, 1.0)
        int16_data = (clipped * 32767).astype(np.int16)
        
        await ws.send(int16_data.tobytes())

# =========================
# 🔊 TTS (gTTS / espeak-ng + Pygame)
# =========================
pygame.mixer.init()

async def speak_malayalam(text):
    global use_gtts
    
    if use_gtts:
        try:
            print("[TTS] Generating audio via gTTS...")
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                fname = f.name
            
            tts = gTTS(text=text, lang="ml")
            tts.save(fname)

            print("[TTS] Playing sound...")
            pygame.mixer.music.load(fname)
            pygame.mixer.music.play()
            
            # Wait until playback is completely finished
            while pygame.mixer.music.get_busy():
                await asyncio.sleep(0.1)
            
            # Clean up
            pygame.mixer.music.unload()
            os.unlink(fname)

        except Exception as e:
            print(f"[gTTS ERROR] {e}")
    else:
        try:
            print("[TTS] Generating audio via espeak-ng...")
            # Run espeak-ng asynchronously so it doesn't block the audio receiving loop
            proc = await asyncio.create_subprocess_exec(
                "espeak-ng", "-v", "ml", text
            )
            await proc.wait()
        except Exception as e:
            print(f"[eSpeak ERROR] {e}")

# =========================
# 📩 RECEIVE + TRANSLATE
# =========================
async def receive_text(ws):
    buffer = ""
    async for message in ws:
        if isinstance(message, str):
            if message == "__END__":
                if buffer.strip():
                    print(f"\n[Hindi]: {buffer}")
                    mal = await asyncio.to_thread(translate_nllb, buffer)
                    print(f"[Malayalam]: {mal}")
                    await speak_malayalam(mal)
                    print("\n--- END ---\n")
                buffer = ""
            else:
                buffer += message + " "

# =========================
# 🌐 MAIN LOOP
# =========================
async def main():
    config = {"volume": 95, "system_prompt": "You are a helpful voice assistant."}
    uri = "ws://localhost:8765"

    async with websockets.connect(uri) as ws:
        print("[Client] Connected to WebSocket")
        print("[System] Ready! Press button on GPIO 16 to toggle TTS engines.")

        await ws.send(json.dumps({
            "type": "config_sync",
            "config": config
        }))

        await asyncio.gather(
            send_audio(ws),
            receive_text(ws)
        )

# =========================
# 🌍 TRANSLATION
# =========================
def translate_nllb(text):
    tokenizer.src_lang = "hin_Deva"
    inputs = tokenizer(text, return_tensors="pt")
    forced_bos_token_id = tokenizer.convert_tokens_to_ids("mal_Mlym")
    output = model.generate(**inputs, forced_bos_token_id=forced_bos_token_id)
    return tokenizer.decode(output[0], skip_special_tokens=True)

# =========================
# 🚀 RUN
# =========================
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Exiting")
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()
        pygame.mixer.quit()
