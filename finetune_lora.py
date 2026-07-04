import os
import torch

from dataset import get_dataset
from config import SEED, TRAIN_FILE, VALIDATION_FILE
from config import (
    MODEL_NAME,
    TRAIN_FILE,
    VALIDATION_FILE,
    OUTPUT_DIR,)

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)

from trl import (
    SFTTrainer,
    SFTConfig,
)
from transformers import set_seed

set_seed(SEED)

# ============================================================
# Model Configuration
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"



# ============================================================
# Load Tokenizer
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"


# ============================================================
# Configure Device (macOS)
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

# ============================================================
# Load Base Model
# ============================================================

dtype = torch.float16 if device.type == "mps" else torch.float32

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=dtype,
    trust_remote_code=True,
)

model.config.use_cache = False
model.train()

model.to(device)

print("Model loaded successfully!")
model.gradient_checkpointing_enable()

# ============================================================
# Load Dataset
# ============================================================
print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

train_dataset = get_dataset(TRAIN_FILE)

validation_dataset = get_dataset(VALIDATION_FILE)

print(f"Training Samples   : {len(train_dataset)}")
print(f"Validation Samples : {len(validation_dataset)}")

# ============================================================
# Configure LoRA
# ============================================================

print("=" * 60)
print("Applying LoRA...")
print("=" * 60)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
)
# ============================================================
# Apply LoRA to the Model
# ============================================================
model = get_peft_model(
    model,
    peft_config,
)

model.print_trainable_parameters()
# ============================================================
# Training Configuration
# ============================================================
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    num_train_epochs=2,

    per_device_train_batch_size=2,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    lr_scheduler_type="cosine",

    logging_steps=5,

    save_strategy="epoch",

    optim="adamw_torch",

    weight_decay=0.01,

    warmup_ratio=0.03,

    fp16=False,

    bf16=False,

    max_length=512,

    report_to="none",
)

# ============================================================
# Trainer
# ============================================================
trainer = SFTTrainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=validation_dataset,
)
# ============================================================
# Train
# ============================================================
print("=" * 60)
print("Starting LoRA Fine-Tuning...")
print("=" * 60)

trainer.train()

# ============================================================
# Save the LoRA Adapter and Tokenizer
# ============================================================
print("=" * 60)
print("Saving Adapter...")
print("=" * 60)

trainer.model.save_pretrained(OUTPUT_DIR)

tokenizer.save_pretrained(OUTPUT_DIR)
# ============================================================
# Evaluate the Model
# ============================================================
print("=" * 60)
print("Running Evaluation...")
print("=" * 60)

metrics = trainer.evaluate()

print(metrics)

print("Training Complete!")

