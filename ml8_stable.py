import cv2
import torch
import numpy as np
from ultralytics import YOLO
import torchvision.transforms as transforms
from collections import deque
from PIL import Image
import serial.tools.list_ports
import time

ports=serial.tools.list_ports.comports()
portsList=[port.device for port in ports]
if not portsList:
    print("No serial ports found")
    exit()
print("Available ports: ")
for port in portsList:
    print(port)
val=input("Select Port(e.g., COM3): ").strip()
if(val not in portsList):
    print("port",val,"not found")
    exit()
try:
    serialInst=serial.Serial(val,9600,timeout=1)
    time.sleep(2)
    print("Connected to",val)
except Exception as e:
    print("Exception occured: ",e)
    exit()

# Load YOLOv8 model (nano version for speed)
yolo_model = YOLO("yolov8n.pt")

# Load MiDaS depth estimation model
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()

# Enable CUDA if available (for faster inference)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device)
torch.backends.cudnn.benchmark = True  # Optimized GPU performance

# Define image transformations for MiDaS
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # Reduce size for faster processing
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Open the webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Reduce resolution to improve speed
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Output Stabilization: Use a queue to store last N outputs
output_buffer = deque(maxlen=10)  # Buffer size of 10 frames for smoothing
stable_output = 0  # Final stabilized output

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    front_detected, back_detected = False, False

    # Perform YOLO person detection
    results = yolo_model(frame, verbose=False)[0]  # Get first result

    # Convert frame to RGB and then to PIL image for MiDaS
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)  # Apply transformations

    # Estimate depth
    with torch.no_grad():
        depth_map = midas(img_tensor).squeeze().cpu().numpy()

    # Resize depth map using OpenCV (faster than PIL)
    depth_map = cv2.resize(depth_map, (frame.shape[1], frame.shape[0]))

    # Normalize depth map
    min_depth, max_depth = depth_map.min(), depth_map.max()
    if max_depth > min_depth:
        depth_map = (depth_map - min_depth) / (max_depth - min_depth)  # Normalize to 0-1
    else:
        depth_map = np.zeros_like(depth_map)  # Prevent division by zero

    # Process YOLO results (only detect persons)
    for box in results.boxes.data.cpu().numpy():
        x1, y1, x2, y2, conf, cls = box  # Extract bounding box data

        if int(cls) == 0 and conf > 0.5:  # Process only persons
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])  # Convert to integers

            # Get person's center coordinates
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Get depth value at person's center
            depth = depth_map[center_y, center_x]
            depth = 1 / (depth + 1e-6)  # Convert inverse depth to approximate real-world depth

            # Determine depth range
            if depth <= 4.0:
                front_detected = True
            else:
                back_detected = True

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"Depth: {depth:.2f}m"
            cv2.putText(frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Determine raw output value based on detected depth regions
    if front_detected and back_detected:
        raw_output = 3
    elif front_detected:
        raw_output = 1
    elif back_detected:
        raw_output = 2
    else:
        raw_output = 0

    # Add raw output to the buffer
    output_buffer.append(raw_output)

    # Compute stabilized output (most frequent value in buffer)
    stable_output = max(set(output_buffer), key=output_buffer.count)

    print(f"Output: {stable_output}")
    serialInst.write(stable_output.encode('utf-8'))
    print("Sent: ",stable_output)
    time.sleep(5)

    # Show the frame
    cv2.imshow("Mess Hall Location Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
