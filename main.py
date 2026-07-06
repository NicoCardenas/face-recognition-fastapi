import os

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from controllers.video_recognition import router as video_router
from services.supervision_service import SupervisionService

app = FastAPI(title="Face Recognition API")

# Initialize services
supervision_service = SupervisionService()

# Register the WebSocket route from the controller
app.include_router(video_router)

@app.get("/")
def read_root():
    return {"message": "Welcome to Face Recognition API"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/stream")
def stream_page():
    """
    Returns the HTML page to view the video stream.
    """
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)
