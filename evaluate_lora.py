"""
==========================================================
Evaluate LoRA Fine-Tuned Model
Author: Sahil Yadav
==========================================================
"""

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel

from trl import (
    SFTTrainer,
    SFTConfig,
)

from dataset import get_dataset

from config import (
    MODEL_NAME,
    VALIDATION_FILE,
    VALIDATION_SAMPLE_SIZE,
    OUTPUT_DIR,
)

# ==========================================================
# Device
# ==========================================================

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print("=" * 60)
print("Using Device:", device)
print("=" * 60)

# ==========================================================
# Tokenizer
# ==========================================================

tokenizer = AutoTokenizer.from_pretrained(
    OUTPUT_DIR,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

# ==========================================================
# Load Base Model
# ==========================================================

print("=" * 60)
print("Loading Base Model...")
print("=" * 60)

dtype = torch.float16 if device == "mps" else torch.float32

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=dtype,
    trust_remote_code=True,
)

# ==========================================================
# Load LoRA Adapter
# ==========================================================

print("=" * 60)
print("Loading LoRA Adapter...")
print("=" * 60)

model = PeftModel.from_pretrained(
    base_model,
    OUTPUT_DIR,
)

model.to(device)

model.eval()

print("LoRA Adapter Loaded Successfully!")

# ==========================================================
# Load Validation Dataset
# ==========================================================

print("=" * 60)
print("Loading Validation Dataset...")
print("=" * 60)

validation_dataset = get_dataset(
    VALIDATION_FILE,
    VALIDATION_SAMPLE_SIZE,
)

print(f"Validation Samples : {len(validation_dataset)}")

# ==========================================================
# Evaluation Config
# ==========================================================

evaluation_args = SFTConfig(

    output_dir="evaluation",

    per_device_eval_batch_size=2,

    report_to="none",

)

# ==========================================================
# Trainer
# ==========================================================

trainer = SFTTrainer(
    model=model,
    args=evaluation_args,
    train_dataset=validation_dataset,
    eval_dataset=validation_dataset,
    processing_class=tokenizer,   # or tokenizer=tokenizer if required by your version
)

# ==========================================================
# Evaluate
# ==========================================================

print("=" * 60)
print("Starting Evaluation...")
print("=" * 60)

metrics = trainer.evaluate()

print()

print("=" * 60)
print("Evaluation Results")
print("=" * 60)

for key, value in metrics.items():
    print(f"{key:30} : {value}")

print()

print("Evaluation Complete!")