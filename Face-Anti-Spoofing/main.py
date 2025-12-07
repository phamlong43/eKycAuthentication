import cv2
import numpy as np
import os
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name
from src.default_config import get_default_config

conf = get_default_config()
MODEL_DIR = "./resources/anti_spoof_models"
MODEL_NAME = "2.7_80x80_MiniFASNetV2.pth"
DEVICE_ID = 0

model_test = AntiSpoofPredict(DEVICE_ID)
cropper = CropImage()

# Parse model config
h_input, w_input, model_type, scale = parse_model_name(MODEL_NAME)
model_path = os.path.join(MODEL_DIR, MODEL_NAME)

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 160)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 120)

if not cap.isOpened():
    print("Kh m? ?c camera.")
    exit()

print("ng ch?y... Nh?n Q ? thot.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # L?y bounding box
    bbox = model_test.get_bbox(frame)

    param = {
        "org_img": frame,
        "bbox": bbox,
        "scale": scale,
        "out_w": w_input,
        "out_h": h_input,
        "crop": True,
    }
    if scale is None:
        param["crop"] = False

    img = cropper.crop(**param)
    prediction = model_test.predict(img, model_path)

    label = np.argmax(prediction)
    score = prediction[0][label]
    result_text = "RealFace" if label == 1 else "FakeFace"
    color = (0, 255, 0) if label == 1 else (0, 0, 255)

    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"{result_text}: {score:.2f}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Anti-Spoofing", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
