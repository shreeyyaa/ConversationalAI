# Conversational AI

A small demo of a multilingual (English, Hindi, Marathi) conversational model, built by fine-tuning
[`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) with QLoRA.

This is a learning/demo project, not a production or commercial model.

## Overview

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, per its official model card) |
| Method | QLoRA: 4-bit NF4 base model + LoRA adapters |
| Languages | English, Hindi, Marathi |
| Training hardware | Kaggle, 1x Tesla T4 |
| Output | A LoRA adapter only (about 126 MB, distributed as a ZIP on the GitHub Releases page; no model weights are stored in the repo) |

## Repository layout

```
data/                 Dataset (train.jsonl, validation.jsonl), format guide, small format examples
training/
  kaggle_preflight.py Checks Python, PyTorch, CUDA, GPU and torch>=2.6
  train_qlora.py      QLoRA fine-tuning script (TRL SFTTrainer)
inference/
  chat.py             Terminal chat using the base model + trained adapter (also reused by the web UI)
app/
  app.py              Gradio web chat UI (model loading/generation reused from inference/chat.py)
  ui_parts.py         Sidebar, header and status HTML
  style.css           Styling (sidebar, chat bubbles, composer, responsive rules)
  assets/             Avatar and button icons (SVG)
requirements.txt      Pinned dependencies (PyTorch is installed separately: provided by Kaggle, or a CUDA build locally)
```

## Dataset

200 short conversations in the chat `messages` format (`system`, `user`, `assistant`), one JSON object per line.

| Split | English | Hindi | Marathi | Total |
|---|---|---|---|---|
| Train (`data/train.jsonl`) | 63 | 63 | 54 | 180 |
| Validation (`data/validation.jsonl`) | 7 | 7 | 6 | 20 |
| **Total** | **70** | **70** | **60** | **200** |

- Content: greetings, everyday conversation, general-knowledge questions, instruction following, and multi-turn chats (40 of the 200 conversations).
- All examples use the same system prompt and avoid company-specific claims.
- **Disclosure:** the examples are AI-drafted and have **not** been reviewed by native Hindi or Marathi speakers. Wording and facts may contain errors. Do not treat this dataset as a vetted resource.
- Format details: see [`data/README.md`](data/README.md).

## Training setup

| Setting | Value |
|---|---|
| Quantization | 4-bit NF4, double quantization, fp16 compute |
| LoRA | rank 16, alpha 32, dropout 0.05, all linear layers |
| Epochs | 2 |
| Learning rate | 2e-4 |
| Max sequence length | 1024 |
| Batch size | 1 per device, gradient accumulation 4 (effective batch 4) |
| Precision | FP16 (the T4 has no BF16) |
| Loss | Assistant tokens only (`assistant_only_loss=True`) |
| Trainer | TRL `SFTTrainer` |
| Checkpoints | Every 15 steps, last 2 kept |

Pinned versions are in [`requirements.txt`](requirements.txt): transformers 5.25.0, PEFT 0.22.0, TRL 1.19.0, Accelerate 1.16.0, bitsandbytes 0.50.2, datasets 5.2.0, tokenizers 0.23.3, gradio 6.33.0 (web UI only). Python 3.12/3.13 and Kaggle's preinstalled CUDA PyTorch (>=2.6) are expected.

## Results

Completed run on Kaggle (Tesla T4): 2 epochs, 90 optimizer steps.

| Metric | Training | Evaluation |
|---|---|---|
| Loss | 0.3545 | 0.6411 |
| Token accuracy | 89.96% | 82.46% |

Caveats: the evaluation set is only 20 conversations, and the evaluation loss is higher than the training loss, so these numbers are a rough indication, not a benchmark. No before/after comparison against the base model or human evaluation of Hindi and Marathi quality has been done yet.

## How to run (Kaggle)

1. Upload the project as a Kaggle Dataset and add it to a notebook with a **GPU T4** accelerator and internet enabled.
2. Check the environment:
   ```
   !python training/kaggle_preflight.py
   ```
3. Install the pinned packages, then restart the kernel:
   ```
   !pip install -r requirements.txt
   ```
4. Train. Run it as a separate process so `CUDA_VISIBLE_DEVICES=0` is applied before PyTorch starts:
   ```
   !python training/train_qlora.py
   ```
   The LoRA adapter is written to `/kaggle/working/outputs/qwen3-4b-qlora-adapter/`.
5. Chat with the tuned model (run in-notebook so the input box works):
   ```
   %run inference/chat.py
   ```

## Run the chatbot locally

The trained LoRA adapter (about 126 MB) is too large for a normal Git file, so it is **not in the repository**. It is distributed as a ZIP on the project's **GitHub Releases page**.

**What you need**

- An **NVIDIA GPU** with up-to-date drivers. The 4-bit model path needs CUDA (a 4B model in 4-bit needs roughly 8 GB of VRAM; this has not been measured).
- Python 3.12 or 3.13 and Git.
- About 8 GB of free disk space: **the first run downloads the Qwen3-4B base model (~8 GB)** from Hugging Face. Later runs reuse the cached copy.

### 1. Clone the project

```
git clone https://github.com/shreeyyaa/ConversationalAI.git
cd ConversationalAI
```

### 2. Download the trained adapter from GitHub Releases

1. Open the project's **Releases** page on GitHub and download `qwen3-4b-qlora-adapter.zip`
   (direct link: https://github.com/shreeyyaa/ConversationalAI/releases/download/v1.0.0/qwen3-4b-qlora-adapter.zip).
2. Extract it so the adapter files end up in `outputs/qwen3-4b-qlora-adapter/`. The ZIP contains a top-level `qwen3-4b-qlora-adapter` folder, so extract it into `outputs/`:

   - **Windows (PowerShell)**
     ```powershell
     Expand-Archive -Path "$HOME\Downloads\qwen3-4b-qlora-adapter.zip" -DestinationPath .\outputs
     Test-Path .\outputs\qwen3-4b-qlora-adapter\adapter_config.json   # should print True
     ```
   - **Linux / macOS**
     ```bash
     unzip ~/Downloads/qwen3-4b-qlora-adapter.zip -d outputs
     ls outputs/qwen3-4b-qlora-adapter    # should list adapter_config.json and adapter_model.safetensors
     ```

### 3. Set up Python and install the requirements

Install a **CUDA build of PyTorch first**, then the pinned packages.

- **Windows (PowerShell)**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1            # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

  # Copy the exact install command for your CUDA version from https://pytorch.org/get-started/locally/
  # (the default `pip install torch` on Windows gives a CPU-only build that cannot run this model in 4-bit)

  pip install -r requirements.txt
  ```
  4-bit loading needs `bitsandbytes`, whose Windows support depends on your GPU and driver.

- **Linux**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate

  # Install PyTorch with CUDA (command from https://pytorch.org/get-started/locally/; the default Linux wheel
  # already includes CUDA, but pick the one matching your driver if it is older)
  pip install torch

  pip install -r requirements.txt
  ```

- **macOS**: there is no NVIDIA CUDA on macOS, and this project's loading code requires it, so the chatbot itself cannot run there. You can still preview the interface with `--ui-only` (below):
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install gradio==6.33.0
  ```

### 4. Launch the Gradio chat UI

With the adapter in `outputs/qwen3-4b-qlora-adapter/` (the default location):

```
# Windows (PowerShell)
python app\app.py

# Linux
python app/app.py
```

Then open **http://127.0.0.1:7860** in your browser. Loading takes a few minutes (and the ~8 GB base-model download on the first run); the page appears once the model is ready. Stop the app with `Ctrl+C`.

Options:

- Adapter in another folder: `python app/app.py --adapter /path/to/qwen3-4b-qlora-adapter` (or set the `ADAPTER_PATH` environment variable).
- Different port: `--port 7861`.
- Public link (needed when running on Kaggle): `--share`.
- Terminal chat instead of the browser: `python inference/chat.py`.

## Web chat UI (Gradio)

`app/app.py` is a small browser chat (English, Hindi, Marathi): a gradient sidebar, chat bubbles with avatars, a typing indicator and a "Model Ready / Generating" status pill while the model answers, a **Clear Chat** button, and a message box with a send button. It adapts to narrow screens. It loads the base model in 4-bit and attaches the trained LoRA adapter, reusing the code in `inference/chat.py`.

### UI preview mode (`--ui-only`)

```
python app/app.py --ui-only      # Windows: python app\app.py --ui-only
```

`--ui-only` is **only for previewing the interface**. It loads **no model and no adapter**, shows a "Preview (no model)" status, and **does not generate any AI replies**: your message appears in the chat together with a warning that this is preview mode. It needs only `pip install gradio==6.33.0` (no PyTorch, no GPU), so it also works on machines without an NVIDIA GPU. Use it to check the layout; use the normal command above to actually chat.

The app was written against Gradio 6.33.0 and has not been run end-to-end with the real model yet.

## Notes

- Model weights, checkpoints and the adapter are not committed (see `.gitignore`); only code, docs and the small dataset are. The trained adapter is published as a ZIP on the GitHub Releases page.
- The base model is released under Apache-2.0 according to its [official model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). This repository does not include a license file of its own.
