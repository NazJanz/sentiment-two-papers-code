"""Hugging Face Space (ZeroGPU, Gradio): compares Model B and Model C on one review.

How people / programs use it:
  * Web page : open the Space URL
  * API      : POST {space}/gradio_api/call/predict   {"data": ["your review"]}  -> {"event_id": ...}
               GET  {space}/gradio_api/call/predict/{event_id}                   -> result (event stream)
"""
try:
    import spaces      # preinstalled on Hugging Face; MUST be imported before torch
except ImportError:    # running on a normal computer
    spaces = None

import gradio as gr
from engine import Engine

if spaces is not None:
    @spaces.GPU
    def _zerogpu_placeholder():
        """ZeroGPU Spaces need at least one decorated function. This one is never
        called, so no GPU time is used: both models run on the CPU below."""
        return None

engine = Engine()      # downloads both models from the Hub and loads them once at start-up


def compare(text: str) -> dict:
    """Run Model B (RoBERTa + XGBoost) and Model C (Word2Vec + CNN-RNN) on one review."""
    try:
        return engine.predict_both(text)
    except ValueError as e:                      # empty input
        raise gr.Error(str(e))


with gr.Blocks(title="Sentiment: Model B vs Model C") as demo:
    gr.Markdown("# Amazon Fine Food Reviews: Model B vs Model C\n"
                "**B** = RoBERTa + XGBoost (Mollah et al., IEEE 2024) | "
                "**C** = Word2Vec + CNN-RNN (Abdalla et al., IEEE Access 2023)")
    box = gr.Textbox(lines=4, label="Write a food review")
    btn = gr.Button("Compare both models", variant="primary")
    out = gr.JSON(label="Result")
    gr.Examples(["These cookies are delicious, I will buy them again!",
                 "Terrible taste and the package arrived broken."], inputs=box)
    btn.click(compare, box, out, api_name="predict")

if __name__ == "__main__":
    demo.queue().launch()
