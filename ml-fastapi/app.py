import gradio as gr
from main import app as fastapi_app

# Minimal UI for the Space's main tab while keeping all FastAPI routes live
with gr.Blocks(title="ReValuate API") as demo:
    gr.Markdown("# ReValuate Clothing Price & Usage API")
    gr.Markdown("API is running! Access the interactive FastAPI Swagger docs at **`/docs`**.")

# Mount Gradio onto your existing FastAPI app at /ui so /predict/price, /predict/usage, and /docs stay at the root
app = gr.mount_gradio_app(fastapi_app, demo, path="/ui")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
