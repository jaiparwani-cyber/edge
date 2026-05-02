# train_nllb.py
# Script for fine-tuning NLLB-600M on Hindi-Malayalam dataset

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments
from datasets import load_dataset
import torch

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

# Load dataset (from downloaded IndiaAI dataset)
# Adjust path and format to your downloaded dataset
train_data = load_dataset("path/to/hindi_malayalam_dataset")  # e.g., load from JSON or CSV as per dataset format

def tokenize_function(examples):
    inputs = tokenizer(examples["hindi"], return_tensors="pt", padding=True, truncation=True)
    targets = tokenizer(examples["malayalam"], return_tensors="pt", padding=True, truncation=True)
    return {"input_ids": inputs["input_ids"], "labels": targets["input_ids"]}

tokenized_datasets = train_data.map(tokenize_function, batched=True)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
)

# Train
trainer.train()

# Save fine-tuned model
model.save_pretrained("./fine_tuned_nllb")