from pathlib import Path

# Thư mục gốc của dự án
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Các đường dẫn quan trọng
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR = PROJECT_ROOT / "dataset"
RUNS_DIR = PROJECT_ROOT / "runs"

# Cấu hình cho YOLO
YOLO_CONFIDENCE_THRESHOLD = 0.3  # Hạ ngưỡng xuống 30% để AI bắt được nhiều quả bị che khuất hơn
YOLO_IMAGE_SIZE = 640            # Kích thước ảnh đầu vào mặc định cho mô hình YOLO

# Đường dẫn đến mô hình mặc định (có thể thay đổi qua GUI)
DEFAULT_MODEL_PATH = MODELS_DIR / "yolov8n.pt"

# Các thông số huấn luyện mặc định
TRAIN_EPOCHS = 10
TRAIN_BATCH_SIZE = 8
