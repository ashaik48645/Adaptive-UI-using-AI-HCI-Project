"""Gradio demonstration of an AI-based adaptive user interface."""

import html
import gradio as gr

from adaptive_engine import AdaptiveEngine

engine = AdaptiveEngine()


def _render_panel(result):
    palette = {
        "negative": ("#fff4e5", "#8a4b08", "#fffaf2"),
        "neutral": ("#eef5ff", "#164a7b", "#f8fbff"),
        "positive": ("#edf9f0", "#166534", "#f7fff8"),
    }
    bg, accent, inner = palette[result.label]

    items = "".join(
        f"<li style='margin:6px 0'>{html.escape(item)}</li>"
        for item in result.suggestions
    )

    return f"""
    <div style='border:2px solid {accent}; background:{bg}; padding:18px;
                border-radius:14px; font-family:Arial, sans-serif;'>
      <div style='font-size:12px; text-transform:uppercase; letter-spacing:.08em;
                  color:{accent}; font-weight:700;'>Adaptive mode: {html.escape(result.mode)}</div>
      <h2 style='margin:8px 0 6px 0; color:{accent};'>{html.escape(result.heading)}</h2>
      <p style='margin:0 0 12px 0;'>{html.escape(result.explanation)}</p>
      <div style='background:{inner}; padding:12px; border-radius:10px;'>
        <strong>Recommended interface actions</strong>
        <ul style='margin-bottom:0'>{items}</ul>
      </div>
      <p style='font-size:12px; margin:12px 0 0 0;'>
        AI classification: <strong>{html.escape(result.label)}</strong>
        (confidence {result.confidence:.2f}) | Interaction {result.interaction_count}
      </p>
    </div>
    """


def adapt_interface(message, count):
    result = engine.adapt(message, count)
    status = (
        f"Detected state: {result.label} | Confidence: {result.confidence:.2f} | "
        f"Interaction count: {result.interaction_count}"
    )
    return _render_panel(result), status, result.interaction_count


with gr.Blocks(title="MSAI 631 AI-Based Adaptive UI") as demo:
    gr.Markdown(
        """
        # AI-Based Adaptive User Interface Demonstration
        Enter a short message describing how your interaction is going. A small
        machine-learning model estimates the tone of the message and adapts the
        presentation style and guidance. After repeated interactions, the interface
        can also offer a returning-user shortcut.
        """
    )

    interaction_count = gr.State(0)

    with gr.Row():
        message = gr.Textbox(
            label="Your message",
            placeholder="Example: I am confused and this is not working",
            lines=3,
        )
        submit = gr.Button("Adapt Interface", variant="primary")

    adaptive_panel = gr.HTML()
    status = gr.Textbox(label="Adaptation status", interactive=False)

    submit.click(
        fn=adapt_interface,
        inputs=[message, interaction_count],
        outputs=[adaptive_panel, status, interaction_count],
    )

    gr.Examples(
        examples=[
            ["I am confused and this is not working"],
            ["How do I upload my assignment"],
            ["Great, that solved my problem and I am ready for the next step"],
        ],
        inputs=message,
    )


if __name__ == "__main__":
    demo.launch(share=True)
