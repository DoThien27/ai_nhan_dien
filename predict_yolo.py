import os
import sys
from pathlib import Path
import cv2

# Đặt encoding cho stdout trên Windows để in tiếng Việt không lỗi
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

from src.detector import YOLOFruitDetector
from src.result_processor import ResultProcessor
from src.config import DEFAULT_MODEL_PATH

def main():
    print("="*50)
    print("CHƯƠNG TRÌNH DỰ ĐOÁN ĐỘC LẬP")
    print("="*50)
    
    # 1. Yêu cầu người dùng nhập đường dẫn ảnh
    image_path = input("Nhập đường dẫn tới ảnh cần nhận diện (Kéo thả file ảnh vào đây): ").strip()
    
    # Loại bỏ dấu ngoặc kép nếu người dùng kéo thả file vào console
    if image_path.startswith('"') and image_path.endswith('"'):
        image_path = image_path[1:-1]
        
    if not os.path.exists(image_path):
        print(f"❌ LỖI: Không tìm thấy ảnh tại: {image_path}")
        return
        
    # 2. Khởi tạo và tải mô hình
    print(f"\nĐang tải mô hình YOLO từ: {DEFAULT_MODEL_PATH}")
    detector = YOLOFruitDetector(DEFAULT_MODEL_PATH)
    
    try:
        detector.load_model()
        print("✅ Tải mô hình thành công!")
    except Exception as e:
        print(f"❌ LỖI: {e}")
        if "No such file or directory" in str(e):
            print("Gợi ý: Bạn chưa có mô hình. Hãy tải file yolov8n.pt và đặt vào thư mục models/ trước khi thử lại.")
        return
        
    if detector.is_pretrained_coco_model():
        print("⚠️ LƯU Ý: Bạn đang sử dụng mô hình YOLO COCO mặc định (80 lớp).")
        print("Mô hình này có thể nhận diện táo (apple), cam (orange), chuối (banana) nhưng không chuyên dụng cho trái cây.")
    else:
        print("✅ Bạn đang sử dụng mô hình tùy chỉnh.")
        
    # 3. Dự đoán
    print(f"\nĐang phân tích ảnh: {image_path}...")
    try:
        annotated_img, detections = detector.predict(image_path)
    except Exception as e:
        print(f"❌ LỖI trong quá trình dự đoán: {e}")
        return
        
    # 4. Xử lý kết quả
    processor = ResultProcessor()
    processed = processor.process(detections)
    
    print("\n" + "="*20 + " KẾT QUẢ " + "="*20)
    print(processor.format_for_display(processed))
    
    print("\nChi tiết:")
    for det in processed["detections"][:5]: # In 5 cái đầu tiên
        print(f" - {det['class_name']}: {det['confidence']*100:.1f}%")
    if len(processed["detections"]) > 5:
        print(f"   ... và {len(processed['detections'])-5} đối tượng khác.")
        
    # 5. Lưu ảnh kết quả
    output_path = Path("result_predicted.jpg")
    cv2.imwrite(str(output_path), annotated_img)
    print(f"\n✅ Đã lưu ảnh kết quả kèm Bounding Box tại: {output_path.absolute()}")
    print("="*50)

if __name__ == "__main__":
    main()
