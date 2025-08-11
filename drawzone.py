import cv2
import numpy as np

# 👉 Ảnh bạn muốn vẽ vùng cấm trên đó
image_path = "image6.png"  # ← đổi thành ảnh của bạn
img = cv2.imread(image_path)

if img is None:
    print("❌ Không tìm thấy ảnh. Kiểm tra lại đường dẫn.")
    exit()

# --- Thêm phần resize ảnh ở đây ---
# Lấy kích thước ảnh gốc
original_height, original_width = img.shape[:2]

# Định nghĩa kích thước tối đa mong muốn cho cửa sổ hiển thị
max_display_width = 1200  # Ví dụ: Giới hạn chiều rộng tối đa là 1200 pixels
max_display_height = 800  # Ví dụ: Giới hạn chiều cao tối đa là 800 pixels

# Tính toán tỷ lệ co giãn để ảnh vừa với kích thước tối đa
if original_width > max_display_width or original_height > max_display_height:
    scale_width = max_display_width / original_width
    scale_height = max_display_height / original_height
    scale = min(scale_width, scale_height) # Chọn tỷ lệ nhỏ nhất để đảm bảo cả chiều rộng và chiều cao đều vừa

    # Tính toán kích thước mới
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    # Resize ảnh
    img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
    print(f"✅ Ảnh đã được resize từ ({original_width}x{original_height}) xuống ({new_width}x{new_height}) để phù hợp hiển thị.")
# ----------------------------------

# Biến lưu toạ độ các điểm trong vùng cấm
zone_points = []

# Hàm callback khi click chuột
def draw_zone(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        zone_points.append((x, y))

# Tạo cửa sổ vẽ và gán sự kiện chuột
cv2.namedWindow("Vẽ vùng cấm (nhấn Enter hoặc 'c' để lưu)")
cv2.setMouseCallback("Vẽ vùng cấm (nhấn Enter hoặc 'c' để lưu)", draw_zone)

while True:
    temp_img = img.copy()

    # Vẽ điểm và đường nối
    for i, point in enumerate(zone_points):
        cv2.circle(temp_img, point, 5, (0, 0, 255), -1)
        if i > 0:
            cv2.line(temp_img, zone_points[i-1], point, (0, 255, 0), 2)

    # Nếu đã có 3 điểm trở lên, vẽ đường khép kín
    if len(zone_points) >= 3:
        cv2.polylines(temp_img, [np.array(zone_points)], isClosed=True, color=(0, 255, 255), thickness=2)

    cv2.imshow("Vẽ vùng cấm (nhấn Enter hoặc 'c' để lưu)", temp_img)
    key = cv2.waitKey(1)
    if key == 13 or key == ord('c'):  # Enter hoặc 'c'
        break
    elif key == ord('r'):
        zone_points = []  # Reset nếu cần

cv2.destroyAllWindows()

# Lưu vùng cấm ra file
zone_array = np.array(zone_points)
np.save("zone.npy", zone_array)
h, w = img.shape[:2] # 'img' này phải là ảnh thực tế bạn đã vẽ lên.
np.save("zone_size.npy", np.array([w, h]))
print("✅ Đã lưu vùng cấm vào file 'zone.npy':")
print(zone_array)

h, w = img.shape[:2] # img ở đây là ảnh đã resize (nếu có)
np.save("zone_size.npy", np.array([w, h]))
np.save("zone.npy", zone_array)

print("✅ Đã lưu vùng cấm vào file 'zone.npy':")
print(zone_array)