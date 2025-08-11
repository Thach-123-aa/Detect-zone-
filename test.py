import cv2
import numpy as np
from ultralytics import YOLO

# --- CẤU HÌNH ---
image_path = "image3.png" # Giữ nguyên tên ảnh bạn muốn test
zone_path = "zone.npy"
zone_size_path = "zone_size.npy"
output_path = "output_result_pose_m_conf_01.png" # Đổi tên file output để dễ phân biệt

# --- LOAD ẢNH ---
img = cv2.imread(image_path)
if img is None:
    print("❌ Không tìm thấy ảnh:", image_path)
    exit()

h_now, w_now = img.shape[:2]

# --- LOAD VÙNG CẤM ---
zone = np.load(zone_path)
zone_size = np.load(zone_size_path)  # [w_orig, h_orig]
w_orig, h_orig = zone_size

# Tính hệ số scale
scale_x = w_now / w_orig
scale_y = h_now / h_orig

# Scale lại vùng cấm
zone_scaled = [(int(x * scale_x), int(y * scale_y)) for (x, y) in zone]
zone_polygon = np.array(zone_scaled, dtype=np.int32).reshape((-1, 1, 2))

# --- VẼ VÙNG CẤM ---
cv2.polylines(img, [zone_polygon], isClosed=True, color=(0, 255, 255), thickness=2)

# --- LOAD MODEL YOLO (DÙNG PHIÊN BẢN POSE LỚN HƠN: 'medium') ---
model = YOLO("yolov8m-pose.pt") # <-- THAY ĐỔI TẠI ĐÂY: Dùng mô hình 'medium' pose

# --- DETECT ---
# Giảm ngưỡng tin cậy xuống 0.1 để tăng khả năng bắt người ở xa hoặc nhỏ
results = model(img, conf=0.05) # <-- THAY ĐỔI TẠI ĐÂY: Giảm conf xuống 0.1
boxes = results[0].boxes
keypoints_data = results[0].keypoints # Lấy dữ liệu keypoints

# --- XỬ LÝ TỪNG NGƯỜI ---
for i, box in enumerate(boxes):
    cls_id = int(box.cls[0])
    if cls_id != 0:  # Chỉ xử lý class person (class ID 0)
        continue

    x1, y1, x2, y2 = map(int, box.xyxy[0])
    
    in_zone = False
    check_point_to_draw = None # Điểm để vẽ debug

    # Lấy keypoints của người hiện tại
    person_keypoints = keypoints_data.xy[i].cpu().numpy()
    
    # --- CÁC CHIẾN LƯỢC KIỂM TRA VỚI KEYPOINTS ---

    # Danh sách các keypoint liên quan đến phần dưới cơ thể và hông (ưu tiên kiểm tra)
    lower_body_kp_indices = [11, 12, 13, 14, 15, 16]
    
    points_inside_zone = []

    # 1. Kiểm tra các keypoint phần dưới cơ thể
    for kp_idx in lower_body_kp_indices:
        if kp_idx < len(person_keypoints):
            kp_x, kp_y = person_keypoints[kp_idx, 0], person_keypoints[kp_idx, 1]
            
            if kp_x > 0 and kp_y > 0:
                current_kp_point = (int(kp_x), int(kp_y))
                if cv2.pointPolygonTest(zone_polygon, current_kp_point, False) >= 0:
                    points_inside_zone.append(current_kp_point)
    
    # 2. Nếu không có keypoint phần dưới nào trong vùng cấm, kiểm tra điểm đáy giữa của bounding box
    if not points_inside_zone:
        bottom_mid_x = int((x1 + x2) / 2)
        bottom_mid_y = y2 # Điểm đáy của bounding box
        
        bottom_mid_bbox_point = (bottom_mid_x, bottom_mid_y)
        
        if cv2.pointPolygonTest(zone_polygon, bottom_mid_bbox_point, False) >= 0:
            points_inside_zone.append(bottom_mid_bbox_point)

    # Xác định final 'in_zone' dựa trên các điểm đã thu thập
    if len(points_inside_zone) > 0:
        in_zone = True
        check_point_to_draw = points_inside_zone[0]
    else:
        in_zone = False
        check_point_to_draw = (int((x1 + x2) / 2), y2) # Dùng điểm đáy giữa để vẽ debug

    # --- VẼ KẾT QUẢ ---
    color = (0, 0, 255) if in_zone else (0, 255, 0)
    label = "IN" if in_zone else "OUT"

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if check_point_to_draw:
        cv2.circle(img, check_point_to_draw, 5, color, -1)
    cv2.putText(img, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    # --- VẼ TẤT CẢ CÁC KEYPOINT CỦA SKELETON (ĐỂ HIỂN THỊ) ---
    for kp_idx, kp_coords in enumerate(person_keypoints):
        if kp_coords[0] > 0 and kp_coords[1] > 0:
            kp_color = (255, 255, 0) # Màu vàng cho keypoint
            if check_point_to_draw and int(kp_coords[0]) == check_point_to_draw[0] and int(kp_coords[1]) == check_point_to_draw[1]:
                kp_color = (0, 255, 255) # Màu xanh vàng cho điểm kiểm tra chính
            
            cv2.circle(img, (int(kp_coords[0]), int(kp_coords[1])), 3, kp_color, -1)

    skeleton_connections = [
        (15, 13), (13, 11), # Mắt cá trái - Gối trái - Hông trái
        (16, 14), (14, 12), # Mắt cá phải - Gối phải - Hông phải
        (11, 12),           # Hông trái - Hông phải
        (5, 11), (6, 12),   # Vai - Hông
        (5, 6),             # Vai trái - Vai phải
        (5, 7), (7, 9),     # Vai trái - Khuỷu trái - Cổ tay trái
        (6, 8), (8, 10),    # Vai phải - Khuỷu phải - Cổ tay phải
        (0, 1), (0, 2),     # Mũi - Mắt
        (1, 3), (2, 4)      # Mắt - Tai
    ]

    for start_kp_idx, end_kp_idx in skeleton_connections:
        if start_kp_idx < len(person_keypoints) and end_kp_idx < len(person_keypoints):
            start_point = person_keypoints[start_kp_idx]
            end_point = person_keypoints[end_kp_idx]
            
            if start_point[0] > 0 and start_point[1] > 0 and end_point[0] > 0 and end_point[1] > 0:
                cv2.line(img, (int(start_point[0]), int(start_point[1])),
                              (int(end_point[0]), int(end_point[1])),
                              (0, 165, 255), 1)


# --- LƯU ẢNH KẾT QUẢ ---
cv2.imwrite(output_path, img)
print(f"✅ Đã lưu kết quả vào: {output_path}")