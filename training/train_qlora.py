"""QLoRA fine-tuning of Qwen/Qwen3-4B-Instruct-2507 for the Conversational AI demo.

Designed for a single Kaggle Tesla T4 (16 GB, FP16 only, no BF16).
Run `python training/kaggle_preflight.py` first, then:  python training/train_qlora.py

Reads  : data/train.jsonl, data/validation.jsonl   ({"messages": [...]} per line)
Writes : <outputs>/checkpoints/      regular checkpoints (adapter + optimizer state)
         <outputs>/qwen3-4b-qlora-adapter/   final LoRA adapter only (no base weights)
"""

import logging
import os
import sys
from pathlib import Path

# T4 x2 on Kaggle: use one GPU only (avoids DataParallel / model splitting).
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ----------------------------- Configuration -----------------------------
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
EPOCHS = 2
LEARNING_RATE = 2e-4
MAX_LENGTH = 1024
BATCH_SIZE = 1
GRAD_ACCUM = 4
SAVE_EVERY_STEPS = 15      # ~45 optimizer steps per epoch with 180 examples
LOG_EVERY_STEPS = 5
ASSISTANT_ONLY_LOSS = True  # learn only from assistant replies (set False to train on all tokens)
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = PROJECT_ROOT / "data" / "train.jsonl"
VAL_FILE = PROJECT_ROOT / "data" / "validation.jsonl"
# /kaggle/input is read-only, so write outputs to /kaggle/working on Kaggle.
OUTPUT_ROOT = Path("/kaggle/working/outputs") if Path("/kaggle/working").exists() else PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
ADAPTER_DIR = OUTPUT_ROOT / "qwen3-4b-qlora-adapter"
# -------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("train_qlora")


def fail(message: str) -> None:
    log.error(message)
    sys.exit(1)


def main() -> None:
    # --- Environment checks (clear errors before the slow model load) ---
    try:
        import torch
        import transformers
        import peft
        import trl
        import bitsandbytes  # noqa: F401  (required for 4-bit loading)
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        fail(f"Missing dependency: {e}. Run `pip install -r requirements.txt` and restart the kernel.")

    if not torch.cuda.is_available():
        fail("No CUDA GPU found. In Kaggle: Settings > Accelerator > GPU T4.")
    log.info("GPU: %s | torch %s | transformers %s | peft %s | trl %s",
             torch.cuda.get_device_name(0), torch.__version__, transformers.__version__, peft.__version__, trl.__version__)

    for f in (TRAIN_FILE, VAL_FILE):
        if not f.is_file():
            fail(f"Dataset file not found: {f}")

    # --- Data ---
    train_ds = load_dataset("json", data_files=str(TRAIN_FILE), split="train")
    val_ds = load_dataset("json", data_files=str(VAL_FILE), split="train")
    log.info("Dataset: %d train / %d validation conversations", len(train_ds), len(val_ds))
    if "messages" not in train_ds.column_names or "messages" not in val_ds.column_names:
        fail("Each JSONL line must have a 'messages' field (see data/README.md).")

    # --- QLoRA: 4-bit NF4 base model + LoRA adapters ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # T4 has no BF16
    )
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    args = SFTConfig(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        max_length=MAX_LENGTH,
        assistant_only_loss=ASSISTANT_ONLY_LOSS,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        warmup_steps=5,
        logging_steps=LOG_EVERY_STEPS,
        eval_strategy="steps",
        eval_steps=SAVE_EVERY_STEPS,
        save_strategy="steps",
        save_steps=SAVE_EVERY_STEPS,
        save_total_limit=2,
        report_to="none",
        seed=SEED,
        # TRL otherwise loads in float32; keep non-quantized weights in fp16 for the T4.
        model_init_kwargs={"dtype": torch.float16, "device_map": {"": 0}},
    )

    log.info("Loading %s in 4-bit NF4 (first run downloads ~8 GB)...", MODEL_NAME)
    try:
        trainer = SFTTrainer(
            model=MODEL_NAME,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            quantization_config=bnb_config,
            peft_config=lora_config,
        )
    except torch.cuda.OutOfMemoryError:
        fail("CUDA out of memory while loading. Restart the kernel to free GPU memory, or lower MAX_LENGTH.")
    except OSError as e:
        fail(f"Could not load '{MODEL_NAME}': {e}. Check internet access is enabled in the Kaggle notebook.")

    # TRL casts trainable LoRA weights of quantized models to bf16, which a T4 lacks.
    # Keep them in fp32; fp16 autocast + GradScaler handle the mixed precision.
    for p in trainer.model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainer.model.print_trainable_parameters()

    # --- Train ---
    log.info("Starting training: %d epochs, effective batch size %d", EPOCHS, BATCH_SIZE * GRAD_ACCUM)
    try:
        trainer.train()
    except torch.cuda.OutOfMemoryError:
        fail("CUDA out of memory during training. Lower MAX_LENGTH (e.g. 512) and restart the kernel.")

    # --- Save only the LoRA adapter ---
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ADAPTER_DIR))
    trainer.processing_class.save_pretrained(str(ADAPTER_DIR))
    log.info("Done. LoRA adapter saved to: %s", ADAPTER_DIR)


if __name__ == "__main__":
    main()
