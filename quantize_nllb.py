import os
import torch
from transformers import AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "nllb")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "nllb_quant")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Loading FP32 model from {MODEL_DIR}...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

print("Quantizing model to INT8...")
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

output_path = os.path.join(OUTPUT_DIR, "nllb_quant.pt")
torch.save(quantized_model.state_dict(), output_path)
print(f"Saved quantized checkpoint to {output_path}")
