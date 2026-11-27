import os
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np

from src.config import YOLO_CONFIDENCE_THRESHOLD, YOLO_IMAGE_SIZE

class YOLOFruitDetector:
    def __init__(self, model_path):
        """
        Khởi tạo bộ nhận diện YOLO.
        
        Args:
            model_path (str or Path): Đường dẫn đến file mô hình (.pt).
        """
        self.model_path = Path(model_path)
        self.model = None
        self.class_names = {}
        
    def load_model(self):
        """
        Tải mô hình YOLO từ file.
        
        Returns:
            bool: True nếu tải thành công, False nếu có lỗi.
        """
        if not self.model_path.exists():
            if self.model_path.name == "yolov8n.pt":
                print("Đang tự động tải mô hình yolov8n.pt từ internet...")
                self.model = YOLO("yolov8n.pt")
                # Sau khi tải xong, YOLO sẽ lưu file yolov8n.pt ở thư mục gốc, ta có thể tự chuyển nó vào models/
                if Path("yolov8n.pt").exists():
                    import shutil
                    shutil.move("yolov8n.pt", str(self.model_path))
                self.class_names = self.model.names
                return True
            else:
                raise FileNotFoundError(f"Không tìm thấy mô hình tại: {self.model_path}. Vui lòng kiểm tra lại.")
            
        try:
            self.model = YOLO(str(self.model_path))
            self.class_names = self.model.names  # Lấy danh sách tên các lớp từ mô hình
            return True
        except Exception as e:
            raise RuntimeError(f"Lỗi khi tải mô hình: {str(e)}")

    def predict(self, image_path, conf_thresh=YOLO_CONFIDENCE_THRESHOLD, imgsz=YOLO_IMAGE_SIZE):
        """
        Thực hiện dự đoán trên một hình ảnh.
        
        Args:
            image_path (str or Path): Đường dẫn tới ảnh cần nhận diện.
            conf_thresh (float): Ngưỡng tin cậy.
            imgsz (int): Kích thước ảnh đầu vào.
            
        Returns:
            tuple: (ảnh đã vẽ bounding box dạng numpy array, danh sách kết quả chi tiết)
        """
        if self.model is None:
            raise RuntimeError("Mô hình chưa được tải. Vui lòng gọi load_model() trước khi predict().")
            
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Không tìm thấy ảnh tại: {image_path}")
            
        # Sử dụng OpenCV để đọc ảnh. Hỗ trợ tốt đường dẫn tiếng Việt nếu cần (bằng cách dùng np.fromfile)
        # Tuy nhiên cv2.imread thường gặp lỗi với đường dẫn có dấu trên Windows, nên ta đọc qua numpy:
        img_array = np.fromfile(str(image_path), np.uint8)
        original_img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if original_img is None:
            raise ValueError("Không thể đọc ảnh. Có thể định dạng ảnh không được hỗ trợ.")

        # Dự đoán bằng YOLO
        results = self.model.predict(
            source=original_img, 
            conf=conf_thresh, 
            imgsz=imgsz, 
            verbose=False # Tắt log chi tiết của YOLO để console sạch hơn
        )
        
        # Kết quả trả về của Ultralytics YOLO cho 1 ảnh là 1 đối tượng r[0]
        result = results[0]
        
        # Vẽ bounding box lên ảnh
        annotated_img = result.plot()
        
        # Trích xuất thông tin chi tiết
        detections = []
        for box in result.boxes:
            # Lấy thông tin
            class_id = int(box.cls[0].item())
            class_name = self.class_names.get(class_id, f"Class_{class_id}")
            confidence = float(box.conf[0].item())
            
            # Tọa độ [x1, y1, x2, y2]
            coords = box.xyxy[0].tolist()
            
            detections.append({
                "class_name": class_name,
                "confidence": confidence,
                "box": coords
            })
            
        return annotated_img, detections

    def is_pretrained_coco_model(self):
        """
        Kiểm tra xem đây có phải là mô hình YOLO mẫu (huấn luyện trên COCO dataset 80 lớp)
        hay là mô hình do người dùng tự huấn luyện trên bộ dữ liệu trái cây.
        
        Returns:
            bool: True nếu là mô hình COCO (80 lớp), False nếu là mô hình tùy chỉnh.
        """
        if self.class_names and len(self.class_names) == 80:
            # Mô hình YOLO COCO mặc định có 80 lớp
            return True
        return False
