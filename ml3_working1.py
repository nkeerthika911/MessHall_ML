import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision.transforms import Compose, ToTensor, Normalize
import torchvision.transforms as transforms
from PIL import Image

# Load YOLOv8 model
yolo_model = YOLO("yolov8n.pt")

# Load MiDaS depth estimation model
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()

# Define image transformations for MiDaS
transform = Compose([
    transforms.Resize((384, 384)),
    ToTensor(),
    Normalize(mean=[0.5], std=[0.5])
])

# Open the webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Perform YOLO person detection
    results = yolo_model(frame)

    # Convert frame to RGB and then to PIL image for MiDaS
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)  # Convert NumPy array to PIL Image
    img_tensor = transform(img_pil).unsqueeze(0)  # Apply transformations and add batch dimension

    # Estimate depth
    with torch.no_grad():
        depth_map = midas(img_tensor).squeeze().numpy()

    # Resize depth map to match frame size
    depth_map = cv2.resize(depth_map, (frame.shape[1], frame.shape[0]))

    # Normalize depth map safely
    min_depth, max_depth = depth_map.min(), depth_map.max()
    if max_depth > min_depth:
        depth_map = (depth_map - min_depth) / (max_depth - min_depth)  # Normalize to 0-1
    else:
        depth_map = np.zeros_like(depth_map)  # Prevent division by zero

    # Process YOLO results
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get bounding box coordinates
            conf = box.conf[0].item()  # Confidence score
            cls = int(box.cls[0].item())  # Class ID
            
            # Check if the detected object is a person (COCO class ID for "person" is 0)
            if cls == 0 and conf > 0.5:  # Confidence threshold
                # Get depth value (Z coordinate) from depth map
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                depth = depth_map[center_y, center_x]  # Approximate Z coordinate

                # Convert inverse depth to approximate real-world depth
                depth = 1 / (depth + 1e-6)  # Avoid division by zero

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Display coordinates and depth
                text = f"X:{center_x}, Y:{center_y}, Z:{depth:.2f}"
                cv2.putText(frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                print(f"Person detected at: X={center_x}, Y={center_y}, Z={depth:.2f}")

    # Show the frame
    cv2.imshow("YOLOv8 + MiDaS 3D Person Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
