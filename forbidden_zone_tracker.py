import cv2
import numpy as np
import time
import logging
from collections import defaultdict, deque
import os
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

logger = logging.getLogger(__name__)

class ForbiddenZoneTracker:
    """Hệ thống theo dõi và đếm người với tính năng phát hiện vùng cấm"""
    
    def __init__(self, model_path, confidence_threshold, debug_plane_size):
        logger.info(f"Đang tải mô hình YOLOv8 từ: {model_path}")
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        
        self.CLASS_NAMES_DICT = self.model.model.names
        self.PERSON_CLASS_ID = 0
        
        self.tracked_persons = {}
        self.person_paths = defaultdict(lambda: deque(maxlen=50))
        
        self.persons_in_zone = set()
        self.violation_count = 0
        self.current_violations = set()
        self.violated_ids = set()
        
        self.forbidden_zone = None
        self.homography_matrix = None
        self.debug_plane_size = debug_plane_size
        
        self.tracker = DeepSort(
            max_age=60,
            n_init=5,
            max_iou_distance=0.3
        )
        logger.info("✅ Deep-sort-realtime tracker đã khởi tạo thành công!")
        logger.info("✅ Đã khởi tạo bộ theo dõi vùng cấm thành công!")
    
    def setup_forbidden_zone(self, zone_coords):
        self.forbidden_zone = zone_coords.astype(np.int32)
        logger.info(f"✅ Đã thiết lập vùng cấm với {len(zone_coords)} điểm")
    
    def setup_homography(self, src_points):
        plane_width, plane_height = self.debug_plane_size
        dst_points = np.float32([
            [0, 0],
            [plane_width, 0],
            [plane_width, plane_height],
            [0, plane_height]
        ])
        self.homography_matrix, _ = cv2.findHomography(src_points, dst_points)
        logger.info("✅ Đã thiết lập ma trận Homography")
    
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
        logger.info(f"✅ Đã tải và điều chỉnh kích thước vùng cấm: {original_zone_width}x{original_zone_height} -> {frame_width}x{frame_height}")
        return scaled_zone_coords
    
    def is_point_in_zone(self, point):
        if self.forbidden_zone is None:
            return False
        return cv2.pointPolygonTest(self.forbidden_zone, point, False) >= 0
    
    def get_foot_point(self, bbox):
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int(y2))
    
    def process_frame(self, frame_for_processing, original_size):
        """
        Xử lý một khung hình (đã được resize) và trả về thông tin phát hiện 
        với tọa độ đã được scale về kích thước gốc.
        """
        original_width, original_height = original_size
        processing_height, processing_width = frame_for_processing.shape[:2]
        
        # Tính toán tỉ lệ scale để chuyển đổi tọa độ từ khung hình xử lý về khung hình gốc
        scale_x = original_width / processing_width
        scale_y = original_height / processing_height

        # Chạy model trên khung hình đã được resize
        yolo_results = self.model(frame_for_processing, 
                                  verbose=False, 
                                  conf=self.confidence_threshold, 
                                  classes=[self.PERSON_CLASS_ID])
        
        detections_for_tracker = []
        if yolo_results and yolo_results[0].boxes:
            for box in yolo_results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu())
                w = x2 - x1
                h = y2 - y1
                # Tọa độ vẫn nằm trong hệ quy chiếu của frame_for_processing
                detections_for_tracker.append(([x1, y1, w, h], conf, self.PERSON_CLASS_ID))

        # Cập nhật tracker với các phát hiện trên khung hình đã resize
        tracks = self.tracker.update_tracks(detections_for_tracker, frame=frame_for_processing)
        
        current_frame_ids = set()
        detections_info_for_annotation = []
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            # Lấy bbox trên khung hình đã resize
            x1_res, y1_res, x2_res, y2_res = track.to_ltrb()
            
            confidence = track.get_det_conf()
            
            # Chuyển đổi (scale) tất cả các tọa độ về kích thước của khung hình gốc
            foot_point_resized = self.get_foot_point((x1_res, y1_res, x2_res, y2_res))
            foot_point_original = (int(foot_point_resized[0] * scale_x), int(foot_point_resized[1] * scale_y))

            bbox_original = np.array([
                x1_res * scale_x, y1_res * scale_y,
                x2_res * scale_x, y2_res * scale_y
            ])
            
            # Sử dụng tọa độ gốc để kiểm tra với vùng cấm (đã được scale theo khung hình gốc)
            is_in_zone = self.is_point_in_zone(foot_point_original)
            
            current_frame_ids.add(track_id)
            # Lưu đường đi bằng tọa độ đã scale về gốc
            self.person_paths[track_id].append(foot_point_original)
            
            # Lưu trữ thông tin của người được theo dõi bằng tọa độ gốc
            self.tracked_persons[track_id] = {
                'bbox': bbox_original,
                'confidence': confidence,
                'foot_point': foot_point_original,
                'in_zone': is_in_zone,
                'last_seen': time.time()
            }
            
            if is_in_zone:
                self.persons_in_zone.add(track_id)
                self.current_violations.add(track_id)
                if track_id not in self.violated_ids:
                    self.violated_ids.add(track_id)
                    self.violation_count += 1
                    logger.warning(f"🚨 Phát hiện vi phạm mới! ID người: #{track_id} đã vào vùng cấm.")
            else:
                if track_id in self.current_violations:
                    self.current_violations.discard(track_id)
                self.persons_in_zone.discard(track_id)

            # Chuẩn bị thông tin để trả về, sẵn sàng cho việc vẽ lên khung hình gốc
            detections_info_for_annotation.append({
                'track_id': track_id,
                'bbox': bbox_original,
                'confidence': confidence,
                'foot_point': foot_point_original,
                'in_zone': is_in_zone
            })

        # Xóa các track đã biến mất
        ids_to_remove = [tid for tid in self.tracked_persons.keys() if tid not in current_frame_ids]
        for tid in ids_to_remove:
            self.tracked_persons.pop(tid, None)
            self.person_paths.pop(tid, None)
            self.current_violations.discard(tid)
            self.persons_in_zone.discard(tid)

        return detections_info_for_annotation
    
    def create_debug_plane(self):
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
                logger.warning(f"Cảnh báo: Không thể vẽ vùng cấm trên mặt phẳng debug: {e}")
        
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
                except Exception as e:
                    logger.debug(f"Không thể vẽ điểm trên mặt phẳng debug cho track #{track_id}: {e}")
        
        return debug_plane
    
    def annotate_frame(self, frame, detections_info):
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
            
            x1, y1, x2, y2 = bbox.astype(int)
            
            if track_id in self.current_violations:
                status = "VI PHAM"
                box_color = (0, 0, 255)
                text_color = (255, 255, 255)
            elif track_id in self.persons_in_zone:
                status = "TRONG VUNG"
                box_color = (0, 165, 255)
                text_color = (255, 255, 255)
            else:
                status = "OK"
                box_color = (0, 255, 0)
                text_color = (255, 255, 255)
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(annotated_frame, foot_point, 5, box_color, -1)
            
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