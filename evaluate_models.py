# evaluate_models.py
# Evaluation script for STT using Vosk on Hindi audio dataset
# Uses jiwer for WER calculation
# Dataset: https://github.com/shivam-shukla/Speech-Dataset-in-Hindi-Language

import os
import jiwer
import vosk
import wave
import json
import requests
import zipfile
import io

# Function to download and extract the Hindi speech dataset
def download_dataset():
    url = "https://github.com/shivam-shukla/Speech-Dataset-in-Hindi-Language/archive/refs/heads/main.zip"
    response = requests.get(url)
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall("hindi_dataset")
    return "hindi_dataset/Hindi-Speech-Dataset-in-Hindi-Language-main"

# Function to evaluate STT with Vosk
def evaluate_vosk_stt(dataset_path, model_path="models/vosk-model-small-hi-0.22"):
    # Load Vosk model
    model = vosk.Model(model_path)
    rec = vosk.KaldiRecognizer(model, 16000)

    total_wer = 0
    count = 0

    # Assume dataset has audio files and corresponding text files
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".wav"):
                audio_path = os.path.join(root, file)
                text_path = audio_path.replace(".wav", ".txt")
                if os.path.exists(text_path):
                    with open(text_path, 'r', encoding='utf-8') as f:
                        true_text = f.read().strip()

                    # Transcribe audio
                    wf = wave.open(audio_path, "rb")
                    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
                        continue  # Skip incompatible files
                    while True:
                        data = wf.readframes(4000)
                        if len(data) == 0:
                            break
                        if rec.AcceptWaveform(data):
                            result = json.loads(rec.Result())
                            predicted_text = result.get("text", "")
                    final_result = json.loads(rec.FinalResult())
                    predicted_text += final_result.get("text", "")

                    # Calculate WER
                    wer = jiwer.wer(true_text, predicted_text)
                    total_wer += wer
                    count += 1
                    print(f"File: {file}, WER: {wer:.2f}")

    if count > 0:
        avg_wer = total_wer / count
        print(f"Average WER: {avg_wer:.2f}")
        return avg_wer
    else:
        print("No valid files found for evaluation.")
        return None

# Note: STT fine-tuning is implemented in this repo through `train_prune_vosk.py`.
# This script adapts and prunes a larger Vosk Hindi model into a compact deployment variant.
# Whisper Tiny was evaluated in modelcmp.ipynb for comparison, but Vosk was selected for edge efficiency.

if __name__ == "__main__":
    dataset_path = download_dataset()
    evaluate_vosk_stt(dataset_path)