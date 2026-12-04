"""Gradio web chat UI for the Conversational AI demo (English, Hindi, Marathi).

Reuses inference/chat.py for model loading and generation. Layout lives in ui_parts.py,
styling in style.css, icons in assets/.

Usage:
    python app/app.py [--adapter PATH_OR_HUB_ID] [--port 7860] [--share]
    python app/app.py --ui-only        # interface preview only: no model is loaded, no replies

The adapter can also be set with the ADAPTER_PATH environment variable. It may be a local
folder or a Hugging Face Hub repo id ("user/name"); a Hub adapter is downloaded on first use.
"""

import argparse
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "assets"

# Reuse the existing inference code (also sets CUDA_VISIBLE_DEVICES before PyTorch loads).
sys.path.insert(0, str(APP_DIR.parent / "inference"))
sys.path.insert(0, str(APP_DIR))
import chat  # noqa: E402
import ui_parts  # noqa: E402


def text_of(content) -> str:
    """Gradio may hand back message content as a string or as a list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def build_demo(model, tokenizer, ui_only=False):
    import gradio as gr

    # In UI-only preview mode no model is loaded, so the status pill says so and no reply is produced.
    ready = ui_parts.STATUS_PREVIEW if ui_only else ui_parts.STATUS_READY

    # The message box and Send button are locked while a reply is generated, so a second
    # message (or a stale reply) cannot overwrite the chat history.
    def add_user_message(message, history):
        if not message or not message.strip():
            return gr.update(value="", interactive=True), history, ready, gr.update(interactive=True)
        return (gr.update(value="", interactive=False), history + [{"role": "user", "content": message.strip()}],
                ui_parts.STATUS_BUSY, gr.update(interactive=False))

    def generate(history):
        unlocked = (gr.update(interactive=True), gr.update(interactive=True))  # message box, Send button
        if not history or history[-1]["role"] != "user":
            return (history, ready, *unlocked)  # nothing new to answer (e.g. empty input)
        if ui_only:  # preview: keep the user's message, produce no reply of any kind
            gr.Warning("UI preview mode: no model is loaded, so there is no reply. "
                       "Start the app without --ui-only to chat with the model.")
            return (history, ready, *unlocked)
        turns = [{"role": m["role"], "content": text_of(m["content"])} for m in history]
        turns = turns[-(2 * chat.MAX_HISTORY_EXCHANGES - 1):]  # same history limit as the terminal chat
        messages = [{"role": "system", "content": chat.SYSTEM_PROMPT}] + turns
        try:
            reply = chat.generate_reply(model, tokenizer, messages)  # real model output, no mock text
        except Exception as e:  # includes CUDA out-of-memory; always unlock the inputs
            chat.log.error("Generation failed: %s", e)
            gr.Warning("Generation failed (possibly GPU out of memory). Click 'Clear Chat' and try again.")
            return (history, ready, *unlocked)
        return (history + [{"role": "assistant", "content": reply}], ready, *unlocked)

    with gr.Blocks(title="Conversational AI") as demo:
        with gr.Row(elem_id="shell"):
            with gr.Column(elem_id="sidebar", scale=0, min_width=260):
                gr.HTML(ui_parts.SIDEBAR_HTML, apply_default_css=False)
            with gr.Column(elem_id="main", scale=1, min_width=300):
                with gr.Row(elem_id="topbar"):
                    gr.HTML(ui_parts.HEADER_HTML, apply_default_css=False)
                    status = gr.HTML(ready, elem_id="status", apply_default_css=False)
                with gr.Column(elem_id="chat-card"):
                    chatbot = gr.Chatbot(
                        elem_id="chat", layout="bubble", height="calc(100vh - 340px)", min_height=260,
                        show_label=False, container=False, buttons=[],
                        avatar_images=(str(ASSETS / "user.svg"), str(ASSETS / "bot.svg")),
                        placeholder="Say hello in English, हिंदी or मराठी",
                    )
                with gr.Row(elem_id="composer"):
                    clear = gr.Button("Clear Chat", icon=str(ASSETS / "trash.svg"), elem_id="clear", min_width=150)
                    box = gr.Textbox(
                        elem_id="inputbox", placeholder="Type your message...", show_label=False,
                        container=False, autofocus=True, lines=1, max_lines=4, scale=1,
                    )
                    send = gr.Button("", icon=str(ASSETS / "send.svg"), elem_id="send", min_width=74)

        # Step 1 shows the user message at once; step 2 runs the model. While step 2 is
        # pending, Gradio shows the animated typing bubble inside the chat window.
        # Enter and Send share the same two-step chain; both events are kept so Clear can cancel them.
        chain_events = []
        for trigger in (box.submit, send.click):
            step1 = trigger(add_user_message, [box, chatbot], [box, chatbot, status, send])
            step2 = step1.then(generate, chatbot, [chatbot, status, box, send], show_progress="full")
            chain_events += [step1, step2]
        # Clear cancels any pending UI update, so an old reply cannot bring the history back,
        # and unlocks the inputs. (A reply already running on the GPU still finishes; it is discarded.)
        clear.click(
            lambda: ([], gr.update(value="", interactive=True), ready, gr.update(interactive=True)),
            None, [chatbot, box, status, send], cancels=chain_events,
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio chat UI for the QLoRA-tuned Qwen3 demo.")
    parser.add_argument("--adapter", default=os.environ.get("ADAPTER_PATH") or str(chat.DEFAULT_ADAPTER_DIR),
                        help="Local adapter folder or Hugging Face Hub repo id (default: $ADAPTER_PATH, else outputs/...)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link (needed on Kaggle)")
    parser.add_argument("--ui-only", action="store_true",
                        help="Preview the interface without loading any model (no replies are generated)")
    args = parser.parse_args()

    try:
        import gradio  # noqa: F401
    except ImportError:
        chat.fail("Gradio is not installed. Run `pip install gradio==6.33.0` (UI preview) or "
                  "`pip install -r requirements.txt` (full setup).")

    if args.ui_only:
        chat.log.info("UI-only preview: no model or adapter is loaded and no replies are generated.")
        model, tokenizer = None, None
    else:
        model, tokenizer = chat.load_model(args.adapter)  # exits with a clear message on missing adapter/GPU/packages
    demo = build_demo(model, tokenizer, ui_only=args.ui_only)
    demo.queue(default_concurrency_limit=1)  # one generation at a time on a single GPU
    demo.launch(
        server_name="127.0.0.1", server_port=args.port, share=args.share,
        css=(APP_DIR / "style.css").read_text(encoding="utf-8"),
        allowed_paths=[str(ASSETS)],  # lets Gradio serve the avatar/icon files
        footer_links=[],  # hide the "Use via API / Settings" footer
    )


if __name__ == "__main__":
    main()
