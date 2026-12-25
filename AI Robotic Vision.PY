
import cv2
import time
from ultralytics import YOLO

# =====================================
# AI MODEL
# =====================================

model = YOLO("yolov8n.pt")

# =====================================
# RASPBERRY PI CAMERA
# =====================================

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    print("ERROR: Camera not detected!")
    exit()

print("CAMERA CONNECTED")
print("YOLO OBJECT TRACKING STARTED")

# =====================================
# REAL-TIME OBJECT DETECTION
# =====================================

while True:

    ret, frame = camera.read()

    if not ret:
        print("Camera frame error")
        break

    # YOLO TRACKING
    results = model.track(
        frame,
        persist=True,
        conf=0.40,
        imgsz=416,
        verbose=False
    )

    # Draw detection boxes
    output = results[0].plot()

    # Display detected objects
    if results[0].boxes is not None:

        for box in results[0].boxes:

            class_id = int(box.cls[0])
            object_name = model.names[class_id]

            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            print(
                f"Object: {object_name} | "
                f"Center: X={center_x}, Y={center_y}"
            )

            cv2.circle(
                output,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

    # Display live detection
    cv2.imshow("AI ROBOTIC VISION - YOLO", output)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================================
# STOP
# =====================================

camera.release()
cv2.destroyAllWindows()

print("VISION SYSTEM STOPPED")
