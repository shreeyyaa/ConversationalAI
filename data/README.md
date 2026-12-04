# Dataset format

Training data for fine-tuning `Qwen/Qwen3-4B-Instruct-2507` is stored as **JSONL**: one JSON object per line, UTF-8 encoded, one conversation per object.

## Files

| File | Purpose |
|---|---|
| `train.jsonl` | Training conversations (you create this; not committed) |
| `validation.jsonl` | Held-out conversations for evaluation (you create this; not committed) |
| `train.jsonl.example` | 6 sample conversations (2 English, 2 Hindi, 2 Marathi) |
| `validation.jsonl.example` | 3 sample conversations (1 per language) |

The real `.jsonl` files are git-ignored. To use the examples as a starting point, copy them and drop the `.example` suffix.

## Record schema

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant. ..."},
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]}
```

Rules:

- The top-level key is `messages`, a list of `{"role", "content"}` objects.
- Allowed roles: `system`, `user`, `assistant`.
- Start with one `system` message, then alternate `user` / `assistant`.
- The last message must be from `assistant` (the reply the model learns).
- **Multi-turn** conversations simply continue the alternation: `user, assistant, user, assistant, ...`.
- `content` is plain text. Write Hindi (Devanagari) and Marathi (Devanagari) directly as UTF-8; do not escape them.
- Each record must stay on a single line (no raw line breaks; use `\n` inside strings).

This is the standard chat format. During training it is converted into Qwen's ChatML prompt (`<|im_start|>role ... <|im_end|>`) by the tokenizer's chat template (`tokenizer.apply_chat_template`), and TRL's `SFTTrainer` accepts the `messages` column directly.

## Content guidelines

- Use accurate, general-knowledge answers. Do not invent facts, company policies or personal data.
- Keep the user's language and the assistant's reply language the same.
- Balance languages and include some multi-turn examples.
- The sample files are only illustrations of the format and are far too small for real training.

## Quick validation

```python
import json
for line in open("data/train.jsonl", encoding="utf-8"):
    m = json.loads(line)["messages"]
    assert m[0]["role"] == "system" and m[-1]["role"] == "assistant"
```
