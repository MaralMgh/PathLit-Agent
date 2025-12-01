import gradio as gr
import asyncio

from ..main_agent import run_pathlit_query


async def ask_model(q):
    return await run_pathlit_query(q)


def chat_fn(message, history):
    """Runs full pipeline + clears input + returns streaming UI state."""
    history.append({"role": "user", "content": message})
    result = asyncio.run(ask_model(message))     # full run

    history.append({"role": "assistant", "content": result})
    return "", history


# ========================= GRADIO UI =========================

with gr.Blocks() as ui:
    gr.Markdown("### 🔬 PathLit-Agent: A Multi-Stage AI Literature Mining System for Pathway-Focused Biomedical Insight")

    chat = gr.Chatbot(height=500)

    with gr.Row():
        input_box = gr.Textbox(
            placeholder="Ask a pathway question…",
            show_label=False
        )

    status = gr.Markdown("")


    # -------- Loading indicator handlers --------
    def show_loading():
        return "⏳ Running full multi-agent pipeline… please wait."

    def hide_loading():
        return ""

    input_box.submit(show_loading, None, status) \
             .then(chat_fn, [input_box, chat], [input_box, chat]) \
             .then(hide_loading, None, status)

ui.launch(server_name="0.0.0.0", server_port=7860)
