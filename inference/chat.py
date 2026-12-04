"""Terminal chat with the QLoRA-tuned Qwen3-4B-Instruct-2507 demo (English, Hindi, Marathi).

Usage:  python inference/chat.py [adapter]
        adapter = local adapter folder, or a Hugging Face Hub repo id such as "user/name"
Type 'exit' or 'quit' to leave.

Kaggle note: `!python` cells cannot read keyboard input. Run it inside the notebook
with `%run inference/chat.py` instead, so the input box appears under the cell.
"""

import logging
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU is enough (Kaggle T4 x2)

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
# Must match the system prompt used in the training data.
SYSTEM_PROMPT = "You are a helpful assistant. Answer accurately and concisely in the language the user writes in."
MAX_NEW_TOKENS = 512
MAX_HISTORY_EXCHANGES = 6  # keep the last N user/assistant pairs to stay inside the context budget

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path("/kaggle/working/outputs") if Path("/kaggle/working").exists() else PROJECT_ROOT / "outputs"
DEFAULT_ADAPTER_DIR = OUTPUT_ROOT / "qwen3-4b-qlora-adapter"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("chat")


def fail(message: str) -> None:
    log.error(message)
    sys.exit(1)


def load_model(adapter):
    """Load the 4-bit base model and attach the LoRA adapter.

    `adapter` is a local folder containing adapter_config.json, or a Hugging Face Hub
    repo id ("user/name"), in which case the small adapter is downloaded on first use.
    """
    adapter = str(adapter)
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import bitsandbytes  # noqa: F401  (required for 4-bit loading)
    except ImportError as e:
        fail(f"Missing dependency: {e}. Run `pip install -r requirements.txt` and restart the kernel.")

    if Path(adapter).is_dir():
        if not (Path(adapter) / "adapter_config.json").is_file():
            fail(f"Folder has no adapter_config.json: {adapter}")
    elif not re.fullmatch(r"[\w.-]+/[\w.-]+", adapter):
        fail(f"LoRA adapter not found: {adapter}\nTrain first with training/train_qlora.py, then pass the adapter "
             "folder or a Hugging Face Hub repo id (user/name).")
    if not torch.cuda.is_available():
        fail("No CUDA GPU found. In Kaggle: Settings > Accelerator > GPU T4.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    log.info("Loading %s (4-bit NF4) on %s ...", MODEL_NAME, torch.cuda.get_device_name(0))
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, quantization_config=bnb_config, dtype=torch.float16, device_map={"": 0}
        )
        log.info("Attaching LoRA adapter from %s", adapter)
        model = PeftModel.from_pretrained(model, adapter)
    except torch.cuda.OutOfMemoryError:
        fail("CUDA out of memory while loading. Restart the kernel to free GPU memory.")
    except OSError as e:
        fail(f"Could not load the model or adapter '{adapter}': {e}\n"
             "If the adapter is a local folder, check the path; if it is a Hub repo id, check the name and your login.")
    model.eval()
    return model, tokenizer


def generate_reply(model, tokenizer, messages: list) -> str:
    import torch

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,  # sampling values recommended for Qwen3-Instruct-2507
            top_p=0.8,
            top_k=20,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    adapter = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_ADAPTER_DIR)
    model, tokenizer = load_model(adapter)

    history = []  # user/assistant messages; the system prompt is added on every call
    print("\nChat ready. Type in English, Hindi or Marathi. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit"):
            break

        history.append({"role": "user", "content": user_text})
        keep = 2 * MAX_HISTORY_EXCHANGES - 1  # odd length, so the kept history always starts with a user turn
        history = history[-keep:]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
        try:
            reply = generate_reply(model, tokenizer, messages)
        except RuntimeError as e:  # includes torch.cuda.OutOfMemoryError
            history.pop()  # drop the unanswered message so the history stays consistent
            log.error("Generation failed (%s). If this is CUDA out of memory, restart the kernel.", e)
            continue
        history.append({"role": "assistant", "content": reply})
        print(f"AI: {reply}\n")
    print("Goodbye!")


if __name__ == "__main__":
    main()
