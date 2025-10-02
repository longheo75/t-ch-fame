from fastapi import FastAPI, Form
from fastapi.responses import StreamingResponse
import cv2
import os
import io
import requests
import numpy as np

app = FastAPI()

@app.get("/")
def root():
    return {"message": "API đang chạy"}

def extract_smart_last_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Lấy 30 frame cuối để phân tích (có thể đổi số này nếu video dài)
    start_frame = max(0, total_frames - 30)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    candidate_frames = []
    for i in range(start_frame, total_frames):
        ret, frame = cap.read()
        if not ret:
            continue

        # 1. Kiểm tra độ sáng (loại frame đen)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = gray.mean()
        if brightness < 20:  # frame quá tối (đen)
            continue

        # 2. Kiểm tra độ sắc nét bằng Laplacian
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

        # 3. Ưu tiên frame càng gần cuối càng tốt
        weight = (i / total_frames) * 2.0  # càng gần cuối thì điểm càng cao

        score = sharpness + weight * 100  # kết hợp nét + vị trí
        candidate_frames.append((score, frame))

    cap.release()

    if not candidate_frames:
        return None

    # Chọn frame có điểm số cao nhất
    candidate_frames.sort(key=lambda x: x[0], reverse=True)
    return candidate_frames[0][1]

@app.post("/process_video_url/")
async def process_video_url(video_url: str = Form(...)):
    # Tải video từ link về file tạm
    video_path = "temp_video.mp4"
    with open(video_path, "wb") as f:
        resp = requests.get(video_url, stream=True)
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)

    # Trích xuất frame cuối thông minh
    frame = extract_smart_last_frame(video_path)
    if frame is None:
        os.remove(video_path)
        return {"error": "Không tìm thấy frame hợp lệ"}

    # Encode ảnh sang JPEG
    _, buffer = cv2.imencode(".jpg", frame)
    img_bytes = buffer.tobytes()

    # Xoá file video tạm
    os.remove(video_path)

    # Trả về ảnh trực tiếp
    return StreamingResponse(io.BytesIO(img_bytes), media_type="image/jpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
