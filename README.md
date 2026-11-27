# AI Fruit Detection - YOLOv8

Dự án nhận diện và đếm số lượng các loại trái cây sử dụng mô hình **YOLOv8n** (`ultralytics`), kết hợp giao diện Desktop hiện đại viết bằng **CustomTkinter**. Dự án hỗ trợ đầy đủ quy trình từ nhập/kiểm tra dataset, huấn luyện mô hình cho đến suy luận (nhận diện) qua giao diện hoặc dòng lệnh.

---

## 1. Các loại trái cây hỗ trợ (6 Classes)

Mô hình được cấu hình trong [`dataset/data.yaml`](dataset/data.yaml) để nhận diện **6 loại quả**:

| Class ID | Tên lớp (`names`) | Tiếng Việt |
| :---: | :--- | :--- |
| `0` | `apple` | Táo |
| `1` | `banana` | Chuối |
| `2` | `grape` | Nho |
| `3` | `orange` | Cam |
| `4` | `pineapple` | Dứa (Thơm) |
| `5` | `watermelon` | Dưa hấu |

### Thông tin Dataset hiện tại
- **Tập huấn luyện (`train`)**: `7,108` ảnh và `7,108` file nhãn `.txt`
- **Tập kiểm tra (`val`)**: `914` ảnh và `914` file nhãn `.txt`
- **Tổng cộng**: `8,022` ảnh theo chuẩn YOLO (`class_id x_center y_center width height`)

---

## 2. Công nghệ sử dụng

- **Ngôn ngữ**: Python 3.11+
- **AI / Deep Learning**: `ultralytics>=8.0.0` (YOLOv8n), PyTorch
- **Giao diện Desktop**: `customtkinter>=5.2.0` (Dark theme)
- **Xử lý hình ảnh**: `opencv-python>=4.8.0`, `Pillow>=10.0.0`

---

## 3. Cấu trúc dự án

```text
AI_Fruit_Detection_YOLO/
├── assets/                     # Hình ảnh biểu đồ và kết quả minh họa cho README
├── dataset/
│   ├── data.yaml               # Khai báo đường dẫn và 6 lớp trái cây
│   ├── images/
│   │   ├── train/              # Ảnh huấn luyện (7,108 ảnh)
│   │   └── val/                # Ảnh kiểm tra (914 ảnh)
│   └── labels/
│       ├── train/              # Nhãn YOLO tương ứng tập train
│       └── val/                # Nhãn YOLO tương ứng tập val
├── models/
│   ├── README.md               # Hướng dẫn lưu trữ trọng số (.pt)
│   └── yolov8n.pt              # Trọng số cơ sở YOLOv8 Nano (không đẩy lên Git)
├── runs/
│   └── fruit_detection/        # Kết quả huấn luyện, biểu đồ & weights/best.pt
├── src/
│   ├── __init__.py
│   ├── config.py               # Cấu hình đường dẫn, ngưỡng tin cậy, epochs, batch size
│   ├── detector.py             # Lớp YOLOFruitDetector tải mô hình và dự đoán
│   ├── result_processor.py     # Tổng hợp, đếm số lượng từng loại quả
│   ├── gui.py                  # Giao diện chính (FruitDetectionApp)
│   ├── dataset_gui.py          # Cửa sổ nhập dataset tự động (chia 80% Train / 20% Val)
│   └── training_gui.py         # Cửa sổ huấn luyện YOLOv8 trực tiếp trên GUI
├── tools/
│   └── check_dataset.py        # Công cụ kiểm tra cấu trúc và tính hợp lệ của dataset
├── main.py                     # Điểm khởi chạy ứng dụng Desktop
├── train_yolo.py               # Script huấn luyện mô hình YOLOv8n
├── predict_yolo.py             # Script dự đoán độc lập qua dòng lệnh
├── requirements.txt            # Danh sách thư viện cần cài đặt
└── README.md
```

---

## 4. Cài đặt môi trường

Mở Terminal / PowerShell tại thư mục gốc của dự án và thực hiện:

```bash
# 1. Tạo môi trường ảo
python -m venv .venv

# 2. Kích hoạt môi trường ảo (Windows)
.venv\Scripts\activate

# 3. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

> **Lưu ý phần cứng**: Dự đoán qua giao diện chạy tốt trên **CPU**. Khi huấn luyện (`train`), hệ thống tự động ưu tiên **GPU NVIDIA (CUDA)** nếu có, hoặc tự chuyển sang **CPU** nếu máy không có GPU.

---

## 5. Hướng dẫn sử dụng

### 5.1. Chạy ứng dụng Desktop (`main.py`)

```bash
python main.py
```

Các chức năng chính trên giao diện:
- **Chọn ảnh & Nhận diện**: Hiển thị song song **Ảnh Gốc** và **Ảnh Kết Quả** (kèm bounding box), thống kê tổng số đối tượng và số lượng từng loại quả. Tác vụ nhận diện chạy trên luồng phụ (`threading`) để tránh treo giao diện.
- **Lưu ảnh kết quả / Xóa kết quả**: Lưu ảnh đã gắn nhãn về máy hoặc làm mới vùng hiển thị.
- **Quản lý Dataset**: Nhập nhanh thư mục chứa ảnh + file nhãn `.txt` cùng tên, tự động chia ngẫu nhiên **80% Train – 20% Val** vào đúng cấu trúc `dataset/`.
- **Huấn luyện AI**: Tùy chỉnh `Epochs` và `Batch`, chạy `train_yolo.py` và theo dõi log huấn luyện trực tiếp ngay trên giao diện.

> **Sử dụng mô hình đã huấn luyện**: Mặc định `src/config.py` trỏ tới `models/yolov8n.pt` (`YOLO_CONFIDENCE_THRESHOLD = 0.3`, `YOLO_IMAGE_SIZE = 640`). Sau khi train xong, hãy copy file `runs/fruit_detection/weights/best.pt` vào thư mục `models/` và cập nhật `DEFAULT_MODEL_PATH` trong `src/config.py`.

### 5.2. Kiểm tra Dataset (`tools/check_dataset.py`)

```bash
python tools/check_dataset.py
```

Script sẽ kiểm tra cấu trúc `images/train`, `images/val`, `labels/train`, `labels/val`, file `data.yaml`, sự khớp tên giữa ảnh và nhãn, cũng như định dạng tọa độ chuẩn hóa `[0, 1]`.

### 5.3. Huấn luyện mô hình qua dòng lệnh (`train_yolo.py`)

```bash
python train_yolo.py
```

Hoặc truyền tham số trực tiếp (hỗ trợ chạy tự động không cần xác nhận):

```bash
python train_yolo.py --epochs 10 --batch-size 8 --auto
```

Kết quả huấn luyện và trọng số (`best.pt`, `last.pt`) được lưu tại `runs/fruit_detection/weights/`.

### 5.4. Dự đoán độc lập qua Console (`predict_yolo.py`)

```bash
python predict_yolo.py
```

Kéo thả hoặc nhập đường dẫn ảnh vào console, chương trình sẽ in ra thống kê số lượng quả và xuất ảnh kết quả tại `result_predicted.jpg`.

---

## 6. Kết quả huấn luyện tham khảo

Một lần chạy thử nghiệm hiện có trong `runs/fruit_detection/` (huấn luyện **5 epochs**, `batch=50`, `imgsz=640` trên CPU với `yolov8n.pt`) ghi nhận các chỉ số tại epoch 5:

- **Precision (B)**: `0.509`
- **Recall (B)**: `0.386`
- **mAP@50**: `0.395`
- **mAP@50-95**: `0.253`

*(Khuyến nghị tăng số epochs lên 30–50+ trên GPU để mô hình đạt độ chính xác cao hơn.)*

### Biểu đồ quá trình huấn luyện (Loss & Metrics)
![Biểu đồ kết quả huấn luyện YOLOv8n](assets/results.png)

### Ma trận nhầm lẫn chuẩn hóa (Confusion Matrix)
![Ma trận nhầm lẫn chuẩn hóa 6 lớp trái cây](assets/confusion_matrix.png)

### Ảnh minh họa dự đoán trên tập kiểm tra (Validation)
![Kết quả dự đoán mẫu trên tập kiểm tra](assets/val_predictions.jpg)

---

## 7. Các lỗi thường gặp

1. **Không tìm thấy `models/yolov8n.pt`**: Nếu chưa có sẵn, lần chạy đầu `YOLOFruitDetector` / `train_yolo.py` sẽ tự động tải `yolov8n.pt` từ internet (cần kết nối mạng).
2. **Lỗi `ModuleNotFoundError: No module named 'src'`**: Luôn chạy lệnh từ thư mục gốc `AI_Fruit_Detection_YOLO` (ví dụ `python main.py`), không chạy trực tiếp file bên trong `src/`.
3. **Lỗi hiển thị tiếng Việt trên Console Windows**: Các file `main.py`, `train_yolo.py`, `predict_yolo.py`, `tools/check_dataset.py` đã cấu hình `sys.stdout.reconfigure(encoding='utf-8')`; nên dùng PowerShell hoặc Windows Terminal để hiển thị tốt nhất.
