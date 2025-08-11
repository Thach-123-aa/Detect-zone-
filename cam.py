import cv2
import sys


RTSP_URL = "rtsp://admin:admin@192.168.1.62:554/unicaststream/1"

def test_camera_connection():
    """
    Kết nối và hiển thị luồng camera RTSP.
    """
    print("Đang cố gắng kết nối tới camera...")
    cap = cv2.VideoCapture(RTSP_URL)

    if not cap.isOpened():
        print(f"❌ Lỗi: Không thể kết nối tới luồng camera tại {RTSP_URL}.")
        print("Vui lòng kiểm tra các yếu tố sau:")
        print("- Địa chỉ IP, cổng, tên người dùng và mật khẩu có chính xác không.")
        print("- Camera có đang hoạt động và được kết nối mạng không.")
        sys.exit(1)

    print("✅ Kết nối thành công! Nhấn 'q' để thoát.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Lỗi khi đọc khung hình. Đang thử lại...")
                # Thử lại kết nối
                cap.release()
                cap = cv2.VideoCapture(RTSP_URL)
                if not cap.isOpened():
                    break
                continue

            cv2.imshow("Camera Stream Test", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Đã đóng kết nối camera.")

if __name__ == "__main__":
    test_camera_connection()