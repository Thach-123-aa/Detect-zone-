import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
from collections import defaultdict, deque
import os
import sys

# --- CẤU HÌNH ---
video_path = "vid7.mp4"
zone_path = "zone.npy"
zone_size_path = "zone_size.npy"
output_video = "output_7.mp4"
model_path = "yolov8m.pt"

# Các điểm Homography (nếu cần)
FIXED_HOMOGRAPHY_SRC_POINTS = np.float32([
    [329, 280],
    [602, 315],
    [967, 491],
    [523, 626]
])

class ForbiddenZoneTracker:
    """Hệ thống theo dõi và đếm người với tính năng phát hiện vùng cấm"""
    
    def __init__(self, model_path="yolov8m.pt", confidence_threshold=0.5):
        print(f"Đang tải mô hình YOLOv8: {model_path}")
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        
        self.CLASS_NAMES_DICT = self.model.model.names
        self.PERSON_CLASS_ID = 0
        
        self.tracked_persons = {}
        self.violation_history = defaultdict(list)
        self.person_paths = defaultdict(lambda: deque(maxlen=50))
        
        self.total_persons_detected = 0
        self.persons_in_zone = set()
        self.violation_count = 0
        self.current_violations = set()
        self.violated_ids = set() # THÊM: Tập hợp để lưu ID của những người đã bị tính vi phạm
        
        self.forbidden_zone = None
        self.homography_matrix = None
        self.debug_plane_size = (330, 120)
        
        # --- KHỞI TẠO DEEP-SORT-REALTIME TRACKER ---
        self.tracker = DeepSort(
            max_age=60,
            n_init=5,
            max_iou_distance=0.3
        )
        print("✅ Deep-sort-realtime tracker đã khởi tạo thành công!")
        
        print("✅ Đã khởi tạo bộ theo dõi vùng cấm thành công!")
    
    def setup_forbidden_zone(self, zone_coords):
        self.forbidden_zone = zone_coords.astype(np.int32)
        print(f"✅ Đã thiết lập vùng cấm với {len(zone_coords)} điểm")
    
    def setup_homography(self, src_points):
        plane_width, plane_height = self.debug_plane_size
        dst_points = np.float32([
            [0, 0],
            [plane_width, 0],
            [plane_width, plane_height],
            [0, plane_height]
        ])
        self.homography_matrix, _ = cv2.findHomography(src_points, dst_points)
        print("✅ Đã thiết lập ma trận Homography")
    
    def load_zone_from_files(self, zone_path, zone_size_path, frame_width, frame_height):
        if not os.path.exists(zone_path) or not os.path.exists(zone_size_path):
            raise FileNotFoundError(f"❌ Không tìm thấy tệp vùng cấm: {zone_path} hoặc {zone_size_path}")
        
        zone_original_coords = np.load(zone_path)
        original_zone_width, original_zone_height = np.load(zone_size_path)
        
        scale_x = frame_width / original_zone_width
        scale_y = frame_height / original_zone_height
        
        scaled_zone_coords = np.array([
            (int(x * scale_x), int(y * scale_y)) for (x, y) in zone_original_coords
        ], dtype=np.int32)
        
        self.setup_forbidden_zone(scaled_zone_coords)
        print(f"✅ Đã tải và điều chỉnh kích thước vùng cấm: {original_zone_width}x{original_zone_height} -> {frame_width}x{frame_height}")
        return scaled_zone_coords
    
    def is_point_in_zone(self, point):
        if self.forbidden_zone is None:
            return False
        return cv2.pointPolygonTest(self.forbidden_zone, point, False) >= 0
    
    def get_foot_point(self, bbox):
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int(y2))
    
    def process_frame(self, frame):
        yolo_results = self.model(frame, 
                                 verbose=False, 
                                 conf=self.confidence_threshold, 
                                 classes=[self.PERSON_CLASS_ID])
        
        detections_for_tracker = []
        if yolo_results and yolo_results[0].boxes:
            for box in yolo_results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu())
                # deep-sort-realtime yêu cầu format [x1, y1, w, h]
                w = x2 - x1
                h = y2 - y1
                detections_for_tracker.append(([x1, y1, w, h], conf, self.PERSON_CLASS_ID))

        # Cập nhật tracker với các phát hiện mới
        tracks = self.tracker.update_tracks(detections_for_tracker, frame=frame)
        
        current_frame_ids = set()
        detections_info_for_annotation = []
        
        for track in tracks:
            # Bỏ qua các track chưa được xác nhận
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            x1, y1, x2, y2 = track.to_ltrb()
            bbox_xyxy = np.array([x1, y1, x2, y2])
            confidence = track.get_det_conf() # Lấy confidence từ detection
            foot_point = self.get_foot_point(bbox_xyxy)
            is_in_zone = self.is_point_in_zone(foot_point)
            
            current_frame_ids.add(track_id)
            self.person_paths[track_id].append(foot_point)
            
            self.tracked_persons[track_id] = {
                'bbox': bbox_xyxy,
                'confidence': confidence,
                'foot_point': foot_point,
                'in_zone': is_in_zone,
                'last_seen': time.time()
            }
            
            # Bắt đầu đoạn code đã được sửa đổi
            if is_in_zone:
                self.persons_in_zone.add(track_id)
                self.current_violations.add(track_id)
                self.violation_history[track_id].append(time.time())
                
                # CHỈ TĂNG violation_count MỘT LẦN DUY NHẤT CHO MỖI ID
                if track_id not in self.violated_ids:
                    self.violated_ids.add(track_id)
                    self.violation_count += 1
            else:
                if track_id in self.current_violations:
                    self.current_violations.discard(track_id)
                self.persons_in_zone.discard(track_id)
            # Kết thúc đoạn code đã được sửa đổi

            detections_info_for_annotation.append({
                'track_id': track_id,
                'bbox': bbox_xyxy,
                'confidence': confidence,
                'foot_point': foot_point,
                'in_zone': is_in_zone
            })

        # Xóa các track cũ không còn trong frame
        ids_to_remove = [tid for tid in self.tracked_persons.keys() if tid not in current_frame_ids]
        for tid in ids_to_remove:
            self.tracked_persons.pop(tid, None)
            self.person_paths.pop(tid, None)
            self.current_violations.discard(tid)
            self.persons_in_zone.discard(tid)

        return detections_info_for_annotation
    
    def create_debug_plane(self):
        # (Giữ nguyên đoạn code này)
        plane_width, plane_height = self.debug_plane_size
        debug_plane = np.zeros((plane_height, plane_width, 3), dtype=np.uint8)
        
        if self.forbidden_zone is not None and self.homography_matrix is not None:
            try:
                zone_on_plane = cv2.perspectiveTransform(
                    self.forbidden_zone.reshape(-1, 1, 2).astype(np.float32), 
                    self.homography_matrix
                ).astype(np.int32)
                cv2.polylines(debug_plane, [zone_on_plane], True, (0, 255, 255), 2)
                cv2.fillPoly(debug_plane, [zone_on_plane], (0, 50, 50))
            except Exception as e:
                print(f"Cảnh báo: Không thể vẽ vùng cấm trên mặt phẳng debug: {e}")
        
        if self.homography_matrix is not None:
            for track_id, info in self.tracked_persons.items():
                try:
                    foot_point = info['foot_point']
                    plane_point = cv2.perspectiveTransform(
                        np.float32([[foot_point]]), self.homography_matrix
                    )[0][0]
                    
                    plane_x, plane_y = int(plane_point[0]), int(plane_point[1])
                    
                    if 0 <= plane_x < plane_width and 0 <= plane_y < plane_height:
                        color = (0, 0, 255) if info['in_zone'] else (0, 255, 0)
                        cv2.circle(debug_plane, (plane_x, plane_y), 4, color, -1)
                        cv2.putText(debug_plane, str(track_id), 
                                    (plane_x + 5, plane_y - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                except Exception:
                    pass
        
        return debug_plane
    
    def annotate_frame(self, frame, detections_info):
        # (Giữ nguyên đoạn code này)
        annotated_frame = frame.copy()
        
        if self.forbidden_zone is not None:
            cv2.polylines(annotated_frame, [self.forbidden_zone], True, (0, 255, 255), 3)
            overlay = annotated_frame.copy()
            cv2.fillPoly(overlay, [self.forbidden_zone], (0, 50, 50))
            cv2.addWeighted(annotated_frame, 0.8, overlay, 0.2, 0, annotated_frame)
        
        for track_id, path in self.person_paths.items():
            if len(path) > 1:
                points = np.array(path, dtype=np.int32)
                color = (0, 0, 255) if track_id in self.current_violations else (0, 255, 0)
                cv2.polylines(annotated_frame, [points], False, color, 2)
        
        for detection in detections_info:
            track_id = detection['track_id']
            bbox = detection['bbox']
            confidence = detection['confidence']
            foot_point = detection['foot_point']
            in_zone = detection['in_zone']
            
            x1, y1, x2, y2 = bbox.astype(int)
            
            if track_id in self.current_violations:
                status = "VI PHAM"
                box_color = (0, 0, 255)
                text_color = (255, 255, 255)
            elif in_zone:
                status = "TRONG VUNG"
                box_color = (0, 165, 255)
                text_color = (255, 255, 255)
            else:
                status = "OK"
                box_color = (0, 255, 0)
                text_color = (255, 255, 255)
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(annotated_frame, foot_point, 5, box_color, -1)
            
            # --- KIỂM TRA VÀ XỬ LÝ LỖI CONFIDENCE ---
            if confidence is not None:
                label = f"Nguoi #{track_id} {confidence:.2f} [{status}]"
            else:
                label = f"Nguoi #{track_id} [{status}]"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                          (x1 + label_size[0], y1), box_color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        stats_y = 30
        stats_color = (255, 255, 255)
        font_scale = 0.7
        thickness = 2
        
        cv2.putText(annotated_frame, f"Tong so nguoi: {len(self.tracked_persons)}", 
                          (10, stats_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, stats_color, thickness)
        cv2.putText(annotated_frame, f"Trong vung cam: {len(self.persons_in_zone)}", 
                          (10, stats_y + 30), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness)
        cv2.putText(annotated_frame, f"Tong so luot vi pham: {self.violation_count}", 
                          (10, stats_y + 60), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)
        cv2.putText(annotated_frame, f"Vi pham hien tai: {len(self.current_violations)}", 
                          (10, stats_y + 90), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)
        
        return annotated_frame

# --- CHẠY CHƯƠNG TRÌNH ---
if __name__ == '__main__':
    # Đảm bảo thư viện deep-sort-realtime đã được cài đặt
    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
    except ImportError:
        print("❌ Lỗi: Thư viện 'deep-sort-realtime' chưa được cài đặt.")
        print("Vui lòng cài đặt bằng lệnh: pip install deep-sort-realtime")
        sys.exit(1)

    tracker = ForbiddenZoneTracker(model_path=model_path)
    tracker.setup_homography(FIXED_HOMOGRAPHY_SRC_POINTS)

    cap = None
    out = None
    start_time = time.time()

    print("🎬 Bắt đầu theo dõi người và phát hiện vùng cấm...")
    print("Nhấn 'q' để thoát sớm")

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Lỗi: Không mở được video từ đường dẫn: {video_path}")
            sys.exit(1)

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (frame_width, frame_height))

        try:
            tracker.load_zone_from_files(zone_path, zone_size_path, frame_width, frame_height)
        except Exception as e:
            print(f"❌ Lỗi khi tải vùng cấm từ file: {e}")
            sys.exit(1)

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            detections_info = tracker.process_frame(frame)
            annotated_frame = tracker.annotate_frame(frame, detections_info)
            debug_plane = tracker.create_debug_plane()
            
            cv2.imshow("Theo doi nguoi - Vung cam", annotated_frame)
            cv2.imshow("Mat phang debug", debug_plane)
            out.write(annotated_frame)
            
            if frame_idx % 30 == 0:
                print(f"🎞️ Khung hinh {frame_idx}, "
                      f"Nguoi hien tai: {len(tracker.tracked_persons)}, "
                      f"Vi pham hien tai: {len(tracker.current_violations)}")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("⏹️ Đã dừng bởi người dùng")
                break

    except KeyboardInterrupt:
        print("\n⏹️ Quá trình xử lý bị gián đoạn bởi người dùng")

    except Exception as e:
        print(f"❌ Lỗi trong quá trình xử lý: {e}")

    finally:
        end_time = time.time()
        total_processing_time = end_time - start_time
        
        if cap is not None:
            cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"\n✅ Quá trình xử lý hoàn tất!")
        print(f"📊 Thống kê cuối cùng:")
        print(f"   - Tổng số khung hình đã xử lý: {frame_idx}")
        print(f"   - Tổng thời gian xử lý: {total_processing_time:.2f} giây")
        if frame_idx > 0 and total_processing_time > 0:
            processed_fps = frame_idx / total_processing_time
            print(f"   - FPS xử lý (trung bình): {processed_fps:.2f} khung hình/giây")
        print(f"   - Tổng số lượt vi phạm được phát hiện: {tracker.violation_count}")
        print(f"   - Video đầu ra đã lưu tại: {output_video}")
