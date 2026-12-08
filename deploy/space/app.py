"""SerpentGuard on Hugging Face Spaces: a "How to use" page, and a "Try it" page with preset photos and uploads.

Inference is engine.py; this file only words the result and lays out the page. Gradio is imported inside build(),
so present() can be tested where Gradio is not installed.
"""
import json
import os
from pathlib import Path

import engine
import fetch_models

HERE = Path(__file__).resolve().parent
EXAMPLES_DIR = HERE / "examples"
EXAMPLES = json.loads((EXAMPLES_DIR / "examples.json").read_text())
HOW_TO_USE = (HERE / "how_to_use.md").read_text()
TITLE = "SerpentGuard"
TAGLINE = "Is this snake dangerous? A photo check for Indian snakes, on the same models as the offline phone app."
MAX_FILE_SIZE = "15mb"
CONCURRENCY = 2
CACHE_SECONDS = 3600  # uploads are deleted after an hour, checked every hour
TOP_K = 3
MODELS_URL_VARIABLE = "SERPENTGUARD_MODELS_URL"

# Titles and advice as the phone app words them (app/lib/models/verdict.dart); "Unknown" keeps the course's name.
VERDICTS = {
    "dangerous": ("Dangerous", "Keep away. If anyone is bitten, go to hospital now."),
    "not_listed": ("Not on the WHO list", "Still keep away. Do not try to handle it."),
    "unknown": ("Unknown: could be dangerous",
                "Keep away and treat it as venomous. If anyone is bitten, go to hospital now."),
    engine.NO_SNAKE: ("No snake found", "Try a closer, sharper photo with the whole snake in view."),
    engine.ERROR: ("Could not check this photo", None),  # the engine's own message is shown
}
SAFETY = ("**This tool cannot replace medical care.** If anyone is bitten, call **108** (ambulance, India) and go "
          "to the nearest hospital with antivenom now. Do not wait for an app, and do not try to catch or kill the "
          "snake.")
CREDITS_NOTE = "Example photos: validation-split photos used under CC licences; authors and links in `examples/CREDITS.md`."


def why(result):
    """The reference pipeline's reason, without its verdict prefix ("dangerous: ...", "we don't know: ...")."""
    if result.verdict in ("dangerous", "unknown"):
        return result.message.split(": ", 1)[-1]
    return None


def species_name(scientific, common):
    return f"{common} ({scientific})" if common else scientific


def present(result):
    """Markdown verdict, {species: probability} for the top 3, and the photo with the snake box (or None)."""
    title, advice = VERDICTS[result.verdict]
    lines = [f"## {title}", advice or result.message]
    if reason := why(result):
        lines.append(f"**Why:** {reason}.")
    if fallback := result.genus_fallback:
        lines.append(f"Most likely genus: *{fallback['genus']}* ({fallback['probability']:.0%})"
                     + (", which has WHO-listed species." if fallback["who_listed"] else "."))
    lines += ["---", SAFETY]
    top3 = {species_name(s, c): p for s, c, p, _ in result.top3}
    image = None if result.image is None else engine.drawn(result)
    return "\n\n".join(lines), top3, image


def zero_gpu(fn):
    """Mark fn as the Space's GPU function: a ZeroGPU Space will not start without one. A no-op off Hugging Face."""
    try:
        import spaces
    except ImportError:
        return fn
    return spaces.GPU(fn)


def build(model):
    import gradio as gr

    @zero_gpu
    def check(upload):
        # Gradio's own image decoding is skipped (preprocess=False) so a non-image reaches the engine's friendly error
        return present(model.analyse(upload.get("path") if isinstance(upload, dict) else upload))

    with gr.Blocks(title=TITLE, delete_cache=(CACHE_SECONDS, CACHE_SECONDS)) as demo:
        gr.Markdown(f"# {TITLE}\n{TAGLINE}")
        with gr.Tabs():
            with gr.Tab("How to use"):
                gr.Markdown(HOW_TO_USE)
            with gr.Tab("Try it"):
                gr.Markdown(SAFETY)
                with gr.Row():
                    with gr.Column():
                        photo = gr.Image(type="filepath", label="Your photo", sources=["upload", "webcam", "clipboard"])
                        button = gr.Button("Check this snake", variant="primary")
                    with gr.Column():
                        verdict = gr.Markdown()
                        top3 = gr.Label(num_top_classes=TOP_K, label="Top 3 species")
                        shown = gr.Image(label="What the model looked at (red box: the snake)", interactive=False)
                gr.Examples(examples=[[str(EXAMPLES_DIR / e["file"])] for e in EXAMPLES], inputs=photo,
                            outputs=[verdict, top3, shown], fn=check, run_on_click=True, cache_examples=False,
                            preprocess=False,
                            example_labels=[e["title"] for e in EXAMPLES], label="Preset examples")
                gr.Markdown(CREDITS_NOTE)
        button.click(check, inputs=photo, outputs=[verdict, top3, shown], preprocess=False)
    return demo.queue(default_concurrency_limit=CONCURRENCY)


if __name__ == "__main__":
    if url := os.environ.get(MODELS_URL_VARIABLE):  # models kept in a separate repo instead of the Space's own files
        fetch_models.fetch(url=url)
    build(engine.Engine()).launch(max_file_size=MAX_FILE_SIZE)
