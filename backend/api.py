import sys
import os

from dotenv import load_dotenv

# Load environment variables from .env file (must be at the top)
load_dotenv()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alert_system import (
    send_otp_email, 
    verify_otp, 
    load_contact, 
    delete_contact, 
    send_whatsapp_alert
)
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import StreamingResponse, RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import tempfile
import time
import cv2

# Import inference modules
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from inference.video_infer import (
    process_video,
    process_webcam,
    process_webcam_raw
)
from shared_state import latest_metrics
from inference.event_log import EVENT_LOGS, add_event


app = FastAPI(title="Crisisense Backend")

# Setup templates and static files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

# App state
app.state.video_path = None
app.state.mode = "video"  # video | webcam_raw | webcam_detect

# JPEG encode params
ENCODE_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 70]

# Target stream frame rate
STREAM_FPS = 25
FRAME_DELAY = 1.0 / STREAM_FPS


# ====================== Pydantic Models ======================
class OTPRequest(BaseModel):
    email: str
    phone: str

class OTPVerify(BaseModel):
    email: str
    otp: str

class DeleteContact(BaseModel):
    confirm: bool = True


# ====================== Routes ======================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """This is the correct signature for current FastAPI + Starlette"""
    return templates.TemplateResponse(
        request=request,           # ← request first (positional or keyword)
        name="index.html",
        context={"request": request}
    )


@app.get("/metrics")
async def metrics():
    return latest_metrics


@app.get("/events")
async def events():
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
async def start_webcam():
    app.state.mode = "webcam_raw"
    add_event("CCTV", "Live CCTV started (raw feed)", "warning")
    return RedirectResponse("/", status_code=303)


@app.post("/start_detection")
async def start_detection():
    app.state.mode = "webcam_detect"
    add_event("DETECTION", "Live detection enabled", "normal")
    return RedirectResponse("/", status_code=303)


@app.post("/stop_webcam")
async def stop_webcam():
    app.state.mode = "video"
    add_event("CCTV", "CCTV stopped", "normal")
    return RedirectResponse("/", status_code=303)


@app.get("/video_feed")
def video_feed():
    def generate():
        last_time = time.time()

        while True:
            if app.state.mode == "webcam_raw":
                for frame in process_webcam_raw():
                    now = time.time()
                    elapsed = now - last_time
                    if elapsed < FRAME_DELAY:
                        time.sleep(FRAME_DELAY - elapsed)
                    last_time = time.time()

                    frame = cv2.resize(frame, (854, 480))
                    _, buf = cv2.imencode(".jpg", frame, ENCODE_PARAMS)
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes()
                           + b"\r\n")

            elif app.state.mode == "webcam_detect":
                for frame in process_webcam():
                    now = time.time()
                    elapsed = now - last_time
                    if elapsed < FRAME_DELAY:
                        time.sleep(FRAME_DELAY - elapsed)
                    last_time = time.time()

                    frame = cv2.resize(frame, (854, 480))
                    _, buf = cv2.imencode(".jpg", frame, ENCODE_PARAMS)
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes()
                           + b"\r\n")

            else:  # video mode
                if app.state.video_path is None:
                    time.sleep(0.2)
                    continue

                for frame in process_video(app.state.video_path):
                    now = time.time()
                    elapsed = now - last_time
                    if elapsed < FRAME_DELAY:
                        time.sleep(FRAME_DELAY - elapsed)
                    last_time = time.time()

                    frame = cv2.resize(frame, (854, 480))
                    _, buf = cv2.imencode(".jpg", frame, ENCODE_PARAMS)
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes()
                           + b"\r\n")

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ====================== Alert API Routes ======================

@app.post("/api/alert/send-otp")
async def api_send_otp(req: OTPRequest):
    phone = req.phone.strip()
    if not phone.startswith("+"):
        return {"success": False, "error": "Phone number must include country code (e.g. +919876543210)"}
 
    result = send_otp_email(req.email.strip(), phone)
    return result
 
 
@app.post("/api/alert/verify-otp")
async def api_verify_otp(req: OTPVerify):
    result = verify_otp(req.email.strip(), req.otp.strip())
    return result
 
 
@app.get("/api/alert/contact")
async def api_get_contact():
    contact = load_contact()
    if contact:
        email = contact["email"]
        phone = contact["phone"]
        masked_email = email[:3] + "***" + email[email.index("@"):]
        masked_phone = phone[:-4] + "****"
        return {
            "configured": True,
            "email": masked_email,
            "phone": masked_phone,
            "verified_at": contact.get("verified_at", "")
        }
    return {"configured": False}
 
 
@app.delete("/api/alert/contact")
async def api_delete_contact():
    delete_contact()
    return {"success": True, "message": "Authority contact removed. Alerts disabled."}
 
 
@app.post("/api/alert/test")
async def api_test_alert():
    result = send_whatsapp_alert(
        crowd_count=350,
        risk_label="DANGER",
        risk_score=100,
        location="TEST ALERT — Camera Feed"
    )
    return result


@app.post("/reset")
async def reset():
    app.state.video_path = None
    app.state.mode = "video"
    latest_metrics.update({
        "count": 0,
        "risk": 0,
        "risk_label": "NORMAL"
    })
    return {"status": "reset"}