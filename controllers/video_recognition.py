import base64
import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import json
import traceback
from services.supervision_service import SupervisionService

router = APIRouter()
supervision_service = SupervisionService()

@router.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Receive base64 encoded frame from client
            data = await websocket.receive_text()

            try:
                # Strip the prefix to get the raw base64 string
                if "," in data:
                    header, encoded = data.split(",", 1)
                else:
                    encoded = data

                # Decode the base64 string to a numpy array
                file_bytes = np.frombuffer(base64.b64decode(encoded), np.uint8)
                frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                # Process the image using the supervision class (which now returns an annotated frame)
                annotated_frame = supervision_service.image_processing(frame)

                # Encode back to JPEG and then to base64
                ret, buffer = cv2.imencode('.jpg', annotated_frame)
                if not ret:
                    continue
                    
                b64_img = base64.b64encode(buffer).decode('utf-8')
                out_url = f"data:image/jpeg;base64,{b64_img}"
                
                # Send back the annotated frame
                await websocket.send_text(out_url)

            except Exception as e:
                print(f"Error processing frame: {e}")
                traceback.print_exc()

    except WebSocketDisconnect:
        print("Client disconnected from WebSocket")