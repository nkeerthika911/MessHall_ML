import torch
import cv2
import numpy as np
from ultralytics import YOLO
from torchvision.transforms import Compose, ToTensor, Normalize
from torch.hub import load

# Load YOLOv8 model (for person detection)
yolo_model = YOLO("yolov8n.pt")

# Load MiDaS model (for depth estimation)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas_model = load("intel-isl/MiDaS", "MiDaS_small").to(device)
midas_model.eval()

# Define preprocessing for MiDaS
transform = Compose([
    ToTensor(),
    Normalize(mean=[0.5], std=[0.5])
])

# Open webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Detect person using YOLO
    results = yolo_model(frame)
    detections = results[0].boxes.data  # Get bounding boxes

    # Process image for MiDaS
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (256, 256))
    img_tensor = transform(img_resized).unsqueeze(0).to(device)

    # Predict depth
    with torch.no_grad():
        depth_map = midas_model(img_tensor)

    depth_map = depth_map.squeeze().cpu().numpy()
    depth_map = cv2.resize(depth_map, (frame.shape[1], frame.shape[0]))

    # Convert depth map to displayable format
    depth_vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
    depth_vis = np.uint8(depth_vis)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

    # Draw detections and estimate 3D coordinates
    for det in detections:
        x1, y1, x2, y2, conf, cls = det.cpu().numpy()

        if int(cls) == 0:  # Class 0 = Person
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)  # Person center
            depth_value = depth_map[cy, cx]  # Depth at this point

            # Approximate 3D coordinates (X, Y, Z)
            X = cx
            Y = cy
            Z = depth_value

            # Draw bounding box and text
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"3D: ({X}, {Y}, {Z:.2f})", (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Show output
    cv2.imshow("Webcam", frame)
    cv2.imshow("Depth Map", depth_vis)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
