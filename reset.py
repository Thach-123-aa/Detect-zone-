from ultralytics import YOLO
import cv2
import numpy as np

print("✅ Testing imports...")
try:
    model = YOLO("yolov8n.pt")
    print("✅ YOLO model loaded successfully!")
    
    # Test with dummy image
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = model.track(dummy_frame, persist=True, verbose=False)
    print("✅ YOLO tracking works!")
    
except Exception as e:
    print(f"❌ Error: {e}")