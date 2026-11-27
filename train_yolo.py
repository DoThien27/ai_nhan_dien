import os
import sys
import torch
from pathlib import Path
from ultralytics import YOLO

# Đặt encoding cho stdout trên Windows để in tiếng Việt
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

from src.config import DATASET_DIR, MODELS_DIR, RUNS_DIR, TRAIN_EPOCHS, TRAIN_BATCH_SIZE, YOLO_IMAGE_SIZE

def check_environment():
    """Kiểm tra môi trường và dataset trước khi huấn luyện."""
    print("="*50)
    print("KIỂM TRA MÔI TRƯỜNG HUẤN LUYỆN")
    print("="*50)
    
    # 1. Kiểm tra thiết bị (Device)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
        print(f"✅ Phát hiện GPU: {torch.cuda.get_device_name(0)}")
        print("Quá trình huấn luyện sẽ sử dụng GPU để tăng tốc.")
    else:
        print("⚠️ Không phát hiện GPU CUDA. Quá trình huấn luyện sẽ chạy trên CPU (có thể rất chậm).")
        print("Gợi ý: Nếu máy tính có GPU NVIDIA, hãy cài đặt CUDA Toolkit và PyTorch phiên bản CUDA.")
        
    # 2. Kiểm tra file cấu hình dataset
    yaml_path = DATASET_DIR / "data.yaml"
    if not yaml_path.exists():
        print(f"❌ LỖI: Không tìm thấy file {yaml_path}.")
        print("Vui lòng tạo file data.yaml theo hướng dẫn trước khi huấn luyện.")
        return False, None
        
    print(f"✅ Đã tìm thấy cấu hình dataset: {yaml_path}")
    
    # 3. Kiểm tra dữ liệu huấn luyện (cơ bản)
    train_images = DATASET_DIR / "images" / "train"
    if not train_images.exists() or len(list(train_images.glob("*.*"))) == 0:
        print("❌ LỖI: Thư mục ảnh huấn luyện trống hoặc không tồn tại.")
        print("Hãy đảm bảo bạn đã chuẩn bị dữ liệu bằng cách chạy file: tools/check_dataset.py")
        return False, None
        
    print(f"✅ Dữ liệu huấn luyện đã sẵn sàng.")
    return True, device

def train():
    is_ok, device = check_environment()
    if not is_ok:
        print("Quá trình huấn luyện bị hủy bỏ do lỗi môi trường.")
        return
        
    print("\n" + "="*50)
    print("CẤU HÌNH HUẤN LUYỆN")
    print("="*50)
    
    # Cấu hình người dùng (có thể thay đổi tại đây)
    epochs = TRAIN_EPOCHS
    batch_size = TRAIN_BATCH_SIZE
    img_size = YOLO_IMAGE_SIZE
    
    # Đọc tham số truyền vào từ dòng lệnh (khi gọi từ GUI)
    if "--epochs" in sys.argv:
        try:
            idx = sys.argv.index("--epochs")
            epochs = int(sys.argv[idx + 1])
        except (ValueError, IndexError):
            pass
            
    if "--batch-size" in sys.argv:
        try:
            idx = sys.argv.index("--batch-size")
            batch_size = int(sys.argv[idx + 1])
        except (ValueError, IndexError):
            pass
    
    # Cho phép người dùng xác nhận
    print(f"- Số vòng lặp (Epochs): {epochs}")
    print(f"- Kích thước batch (Batch size): {batch_size}")
    print(f"- Kích thước ảnh (Image size): {img_size}")
    print(f"- Thiết bị: {device}")
    print("-" * 50)
    
    # Kiểm tra xem có cờ --auto không (chạy từ GUI)
    is_auto = "--auto" in sys.argv
    
    if not is_auto:
        confirm = input("Bạn có muốn bắt đầu huấn luyện với cấu hình này? (y/n): ").strip().lower()
        if confirm != 'y':
            print("Đã hủy quá trình huấn luyện.")
            return
        
    print("\nBẮT ĐẦU HUẤN LUYỆN...")
    try:
        # Tải mô hình cơ sở (thường dùng YOLOv8 nano cho nhẹ)
        base_model_path = MODELS_DIR / "yolov8n.pt"
        if not base_model_path.exists():
            print(f"⚠️ Không tìm thấy {base_model_path}. Hệ thống sẽ tự động tải mô hình YOLOv8n từ internet...")
            model = YOLO("yolov8n.pt") 
        else:
            model = YOLO(str(base_model_path))
            
        # Đường dẫn tuyệt đối cho file yaml (YOLO đôi khi bị lỗi với đường dẫn tương đối)
        abs_yaml_path = (DATASET_DIR / "data.yaml").absolute()
        
        # Tiến hành huấn luyện
        results = model.train(
            data=str(abs_yaml_path),
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            device=0 if device.startswith("cuda") else "cpu",
            project=str(RUNS_DIR),   # Thư mục lưu kết quả
            name="fruit_detection",  # Tên lần chạy
            exist_ok=True            # Ghi đè nếu đã tồn tại thư mục fruit_detection
        )
        
        print("\n" + "="*50)
        print("HUẤN LUYỆN THÀNH CÔNG!")
        print("="*50)
        print("Hãy kiểm tra kết quả trong thư mục 'runs/fruit_detection'.")
        print("File trọng số tốt nhất được lưu tại: runs/fruit_detection/weights/best.pt")
        print("Gợi ý: Hãy copy file best.pt vào thư mục models/ và đổi tên file cấu hình trong src/config.py để ứng dụng sử dụng mô hình này.")
        
    except Exception as e:
        print(f"\n❌ LỖI TRONG QUÁ TRÌNH HUẤN LUYỆN: {str(e)}")

if __name__ == "__main__":
    train()
