import cv2
import sys
import time
import logging

# Import các file đã chia nhỏ
from forbidden_zone_tracker import ForbiddenZoneTracker
from config import *
from logger_config import setup_logging

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    # Cấu hình logging cho toàn bộ ứng dụng
    setup_logging()

    try:
        # Kiểm tra sự tồn tại của các tệp cần thiết trong config
        validate_config()
        
        # Khởi tạo bộ theo dõi
        tracker = ForbiddenZoneTracker(
            model_path=MODEL_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            debug_plane_size=DEBUG_PLANE_SIZE
        )
        tracker.setup_homography(FIXED_HOMOGRAPHY_SRC_POINTS)

        # Mở tệp video
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            logger.error(f"❌ Lỗi: Không mở được video từ đường dẫn: {VIDEO_PATH}")
            sys.exit(1)

        # Lấy thông tin video
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"Đọc video với kích thước {frame_width}x{frame_height} và FPS {fps:.2f}")
        if PROCESSING_RESOLUTION:
            logger.info(f"Kích thước khung hình sẽ được resize về {PROCESSING_RESOLUTION} để xử lý.")

        # Khởi tạo VideoWriter để lưu video đầu ra
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (frame_width, frame_height))

        # Tải và điều chỉnh kích thước vùng cấm theo kích thước video
        try:
            tracker.load_zone_from_files(ZONE_PATH, ZONE_SIZE_PATH, frame_width, frame_height)
        except Exception as e:
            logger.error(f"❌ Lỗi khi tải vùng cấm từ file: {e}")
            sys.exit(1)

        frame_idx = 0
        start_time = time.time()
        
        logger.info("🎬 Bắt đầu theo dõi người và phát hiện vùng cấm...")
        logger.info("Nhấn 'q' để thoát sớm")

        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("Hết video hoặc lỗi đọc frame.")
                break
            
            frame_idx += 1
            
            # Lấy kích thước khung hình gốc
            original_height, original_width = frame.shape[:2]
            
            # Resize khung hình nếu được cấu hình trong config.py
            if PROCESSING_RESOLUTION:
                frame_for_processing = cv2.resize(frame, PROCESSING_RESOLUTION)
            else:
                frame_for_processing = frame

            # Truyền khung hình đã resize (nếu có) và kích thước gốc vào tracker
            # Tracker sẽ tự động scale tọa độ về kích thước gốc
            detections_info = tracker.process_frame(
                frame_for_processing, 
                original_size=(original_width, original_height)
            )
            
            # Vẽ thông tin (đã được scale) lên khung hình GỐC
            annotated_frame = tracker.annotate_frame(frame, detections_info)
            
            # Tạo mặt phẳng debug
            debug_plane = tracker.create_debug_plane()
            
            # Hiển thị kết quả và lưu video
            cv2.imshow("Theo doi nguoi - Vung cam", annotated_frame)
            cv2.imshow("Mat phang debug", debug_plane)
            out.write(annotated_frame)
            
            # Ghi log định kỳ
            if frame_idx % 30 == 0:
                current_fps = frame_idx / (time.time() - start_time)
                logger.info(f"🎞️ Khung hinh {frame_idx}, "
                            f"FPS: {current_fps:.2f}, "
                            f"Nguoi hien tai: {len(tracker.tracked_persons)}, "
                            f"Vi pham hien tai: {len(tracker.current_violations)}")
            
            # Thoát nếu nhấn 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("⏹️ Đã dừng bởi người dùng")
                break

    except FileNotFoundError as e:
        logger.critical(e)
    except KeyboardInterrupt:
        logger.info("\n⏹️ Quá trình xử lý bị gián đoạn bởi người dùng")
    except Exception as e:
        logger.exception(f"❌ Lỗi không xác định trong quá trình xử lý: {e}")

    finally:
        # Dọn dẹp tài nguyên
        end_time = time.time()
        total_processing_time = end_time - start_time if 'start_time' in locals() else 0
        
        if 'cap' in locals() and cap is not None:
            cap.release()
        if 'out' in locals() and out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        # In thống kê cuối cùng
        logger.info("\n✅ Quá trình xử lý hoàn tất!")
        logger.info("📊 Thống kê cuối cùng:")
        processed_frames = frame_idx if 'frame_idx' in locals() else 0
        logger.info(f"   - Tổng số khung hình đã xử lý: {processed_frames}")
        logger.info(f"   - Tổng thời gian xử lý: {total_processing_time:.2f} giây")
        if processed_frames > 0 and total_processing_time > 0:
            processed_fps = processed_frames / total_processing_time
            logger.info(f"   - FPS xử lý (trung bình): {processed_fps:.2f} khung hình/giây")
        if 'tracker' in locals():
            logger.info(f"   - Tổng số lượt vi phạm được phát hiện: {tracker.violation_count}")
        logger.info(f"   - Video đầu ra đã lưu tại: {OUTPUT_VIDEO}")