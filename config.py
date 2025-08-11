
import numpy as np
import os

# --- THÔNG SỐ CHUNG ---
# ĐƯỜNG DẪN TỚI TỆP VIDEO ĐỂ XỬ LÝ.
VIDEO_PATH = "vid7.mp4"
ZONE_PATH = "zone.npy"
ZONE_SIZE_PATH = "zone_size.npy"
# ĐƯỜNG DẪN LƯU TỆP VIDEO ĐẦU RA.
OUTPUT_VIDEO = "output_7.mp4"
MODEL_PATH = "yolov8m.pt"

# <<< THÊM MỚI: KÍCH THƯỚC XỬ LÝ KHUNG HÌNH >>>
# Resize khung hình về kích thước này để tăng tốc độ.
# Lưu ý: Kích thước nhỏ hơn sẽ nhanh hơn nhưng có thể giảm độ chính xác.
# Đặt là None nếu không muốn resize.
PROCESSING_RESOLUTION = (640, 480) 

# Các điểm Homography (nếu cần)
FIXED_HOMOGRAPHY_SRC_POINTS = np.float32([
 [338, 387],
 [600, 321],
 [1039, 522],
 [558, 664]
])

CONFIDENCE_THRESHOLD = 0.5
DEBUG_PLANE_SIZE = (330, 120)

# Cấu hình DeepSort
DEEPSORT_MAX_AGE = 60
DEEPSORT_N_INIT = 5
DEEPSORT_MAX_IOU_DISTANCE = 0.3

# Kiểm tra sự tồn tại của các file cần thiết
def validate_config():
 if not os.path.exists(VIDEO_PATH):
  raise FileNotFoundError(f"❌ Lỗi: Không tìm thấy tệp video tại '{VIDEO_PATH}'")
 if not os.path.exists(ZONE_PATH):
  raise FileNotFoundError(f"❌ Lỗi: Không tìm thấy tệp vùng cấm tại '{ZONE_PATH}'")
 if not os.path.exists(ZONE_SIZE_PATH):
  raise FileNotFoundError(f"❌ Lỗi: Không tìm thấy tệp kích thước vùng cấm tại '{ZONE_SIZE_PATH}'")
 if not os.path.exists(MODEL_PATH):
  raise FileNotFoundError(f"❌ Lỗi: Không tìm thấy tệp mô hình YOLO tại '{MODEL_PATH}'")