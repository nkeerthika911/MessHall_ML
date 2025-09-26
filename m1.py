import cv2
cap = cv2.VideoCapture(0)
img_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Calibration Image", frame)
    
    key = cv2.waitKey(1)
    if key == ord('s'):  # Press 's' to save images
        img_name = f"calib_{img_count}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"Saved {img_name}")
        img_count += 1
    elif key == ord('q'):  # Press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()




















# import cv2
# import numpy as np
# import glob
# CHECKERBOARD = (9, 6) 
# criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
# objpoints = []  
# imgpoints = [] 
# objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
# objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
