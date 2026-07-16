"""PROTOTYPE: credential-blind Gradio shell for the ADR 0009 browser test."""

from pathlib import Path

import gradio as gr


HERE = Path(__file__).resolve().parent
MARKUP = (HERE / "control_plane.html").read_text(encoding="utf-8")
CONTROLLER = (HERE / "controller.js").read_text(encoding="utf-8")


def build_demo() -> gr.Blocks:
    """Build a static shell; intentionally define no token-handling callback."""
    with gr.Blocks(title="ADR 0009 browser Jobs probe", analytics_enabled=False) as demo:
        gr.HTML(MARKUP, js_on_load=f"({CONTROLLER})()")
    return demo


demo = build_demo()


if __name__ == "__main__":
    demo.launch(show_error=False)
