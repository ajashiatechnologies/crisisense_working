# python -m uvicorn api:app --reload

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import StreamingResponse, RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import tempfile, time, cv2, os, sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from inference.video_infer import (
    process_video,
    process_webcam,
    process_webcam_raw
)
from shared_state import latest_metrics
from event_log import EVENT_LOGS, add_event   # 🔑 NEW

app = FastAPI()
templates = Jinja2Templates(directory="templates")

app.mount("/static", StaticFiles(directory="static"), name="static")

app.state.video_path = None
app.state.mode = "video"  # video | webcam_raw | webcam_detect

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/metrics")
def metrics():
    return latest_metrics

# 🔑 EVENT LOG API
@app.get("/events")
def events():
    return list(EVENT_LOGS)

@app.post("/upload")
async def upload(video: UploadFile = File(...)):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp.write(await video.read())
    temp.close()

    app.state.video_path = temp.name
    app.state.mode = "video"

    add_event("VIDEO", "New video uploaded", "normal")

    return RedirectResponse("/", status_code=303)

@app.post("/start_webcam")
def start_webcam():
    app.state.mode = "webcam_raw"
    add_event("CCTV", "Live CCTV started (raw feed)", "warning")
    return RedirectResponse("/", status_code=303)

@app.post("/start_detection")
def start_detection():
    app.state.mode = "webcam_detect"
    add_event("DETECTION", "Live detection enabled", "normal")
    return RedirectResponse("/", status_code=303)

@app.post("/stop_webcam")
def stop_webcam():
    app.state.mode = "video"
    add_event("CCTV", "CCTV stopped", "normal")
    return RedirectResponse("/", status_code=303)

@app.get("/video_feed")
def video_feed():

    def generate():
        while True:
            if app.state.mode == "webcam_raw":
                for frame in process_webcam_raw():
                    _, buf = cv2.imencode(".jpg", frame)
                    yield b"--frame\r\nContent-Type:image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

            elif app.state.mode == "webcam_detect":
                for frame in process_webcam():
                    _, buf = cv2.imencode(".jpg", frame)
                    yield b"--frame\r\nContent-Type:image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

            else:
                if app.state.video_path is None:
                    time.sleep(0.2)
                    continue

                for frame in process_video(app.state.video_path):
                    _, buf = cv2.imencode(".jpg", frame)
                    yield b"--frame\r\nContent-Type:image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.post("/reset")
def reset():
    app.state.video_path = None
    app.state.mode = "video"
    latest_metrics.update({
        "count": 0,
        "risk": 0,
        "risk_label": "NORMAL"
    })
    return {"status": "reset"}
