"""Déploiement en ligne : API et interface dans un seul processus.

API : /   (documentation sur /docs)      Interface : /ui
"""
import importlib.util
import os

import gradio as gr
import uvicorn

PORT = int(os.getenv("PORT", "10000"))
os.environ["API_URL"] = f"http://127.0.0.1:{PORT}"  # avant de charger l'interface

from src.api.main import app as api  # noqa: E402

spec = importlib.util.spec_from_file_location("front_app", "front/app.py")
front = importlib.util.module_from_spec(spec)
spec.loader.exec_module(front)

app = gr.mount_gradio_app(api, front.demo, path="/ui")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
