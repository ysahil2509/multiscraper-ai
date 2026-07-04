# ==========================================================
# Model Configuration
# ==========================================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct" # Base model used for LoRA fine-tuning

# ==========================================================
# Dataset Paths
# ==========================================================

TRAIN_FILE = "dataset/train_clean.csv"
VALIDATION_FILE = "dataset/validation_clean.csv"
TEST_FILE = "dataset/test_clean.csv"

# ==========================================================
# Output Directory
# ==========================================================

OUTPUT_DIR = "lora_model"

# ==========================================================
# Tokenization
# ==========================================================

MAX_LENGTH = 512

# ==========================================================
# Training Parameters
# ==========================================================

USE_SAMPLE = True
SAMPLE_SIZE = 5000
VALIDATION_SAMPLE_SIZE = 500

BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 8

NUM_EPOCHS = 2

LEARNING_RATE = 2e-4

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.03

LOGGING_STEPS = 10

SAVE_STEPS = 100

SEED = 42

# ==========================================================
# LoRA Parameters
# ==========================================================

LORA_RANK = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]