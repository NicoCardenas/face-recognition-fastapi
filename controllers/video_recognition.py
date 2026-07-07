import asyncio
import base64
import traceback

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

import supervision as sv
from services.supervision_service import SupervisionService

router = APIRouter()
supervision_service = SupervisionService()

# Lowres factor applied to the annotated frame before re-encoding for the return path.
# Inference still runs at full captured resolution; only the response shrinks.
RETURN_SCALE = 0.5  # 1920x1088 -> 960x544


@router.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    await websocket.accept()
    tracker = sv.ByteTrack()
    try:
        while True:
            # Receive base64-encoded frame from client
            data = await websocket.receive_text()

            try:
                # Drain queued frames so we always process the latest one
                while True:
                    try:
                        data = await asyncio.wait_for(websocket.receive_text(), timeout=0.001)
                    except asyncio.TimeoutError:
                        break

                # Strip the prefix to get the raw base64 string
                if "," in data:
                    _, encoded = data.split(",", 1)
                else:
                    encoded = data

                # Decode the base64 string to a numpy array
                file_bytes = np.frombuffer(base64.b64decode(encoded), np.uint8)
                frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                if frame is None:
                    print("Error reading frame")
                    continue

                # Offload the blocking YOLO forward pass to a worker thread so the
                # asyncio event loop stays responsive for other WebSocket clients.
                annotated_frame = await asyncio.to_thread(
                    supervision_service.image_inference, frame
                )

                # Downscale return frame before JPEG encode to cut latency + payload.
                if RETURN_SCALE != 1.0:
                    h, w = annotated_frame.shape[:2]
                    annotated_frame = cv2.resize(
                        annotated_frame, (int(w * RETURN_SCALE), int(h * RETURN_SCALE)),
                        interpolation=cv2.INTER_AREA,
                    )

                # Encode back to JPEG and then to base64
                ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ret:
                    continue

                b64_img = base64.b64encode(buffer).decode('utf-8')
                out_url = f"data:image/jpeg;base64,{b64_img}"

                await websocket.send_text(out_url)

            except Exception as e:
                print(f"Error processing frame: {e}")
                traceback.print_exc()

    except WebSocketDisconnect:
        print("Client disconnected from WebSocket")
