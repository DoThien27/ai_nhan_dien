import os
import sys
from pathlib import Path

# Đặt encoding cho stdout trên Windows để in tiếng Việt không lỗi
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

def check_dataset(dataset_path):
    print("="*50)
    print("KIỂM TRA DATASET YOLO")
    print("="*50)
    
    dataset_dir = Path(dataset_path)
    if not dataset_dir.exists():
        print(f"❌ LỖI: Không tìm thấy thư mục dataset tại {dataset_dir}")
        return False
        
    print(f"✅ Đã tìm thấy thư mục dataset tại {dataset_dir}")
    
    sub_dirs = ["images/train", "images/val", "labels/train", "labels/val"]
    all_exist = True
    
    for sub in sub_dirs:
        sub_path = dataset_dir / sub
        if not sub_path.exists():
            print(f"❌ CẢNH BÁO: Không tìm thấy thư mục {sub}")
            all_exist = False
        else:
            print(f"✅ Đã tìm thấy thư mục {sub}")
            
    if not all_exist:
        print("\n❌ Cấu trúc thư mục chưa đúng chuẩn YOLO.")
        print("Vui lòng tạo cấu trúc như sau:")
        print("dataset/")
        print("├── images/")
        print("│   ├── train/")
        print("│   └── val/")
        print("└── labels/")
        print("    ├── train/")
        print("    └── val/")
        return False
        
    # Check data.yaml
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        print("❌ LỖI: Không tìm thấy file data.yaml trong thư mục dataset.")
        return False
    else:
        print("✅ Đã tìm thấy file data.yaml")
        
    print("\n--- Tiến hành kiểm tra dữ liệu ---")
    
    splits = ["train", "val"]
    total_images_all = 0
    total_labels_all = 0
    
    for split in splits:
        print(f"\nKiểm tra tập {split.upper()}:")
        images_dir = dataset_dir / "images" / split
        labels_dir = dataset_dir / "labels" / split
        
        # Danh sách file
        images = [f for f in images_dir.iterdir() if f.is_file() and f.suffix.lower() in ['.jpg', '.png', '.jpeg']]
        labels = [f for f in labels_dir.iterdir() if f.is_file() and f.suffix.lower() == '.txt']
        
        print(f"- Số lượng ảnh: {len(images)}")
        print(f"- Số lượng file nhãn: {len(labels)}")
        
        total_images_all += len(images)
        total_labels_all += len(labels)
        
        # Kiểm tra sự tương ứng
        missing_labels = []
        invalid_labels = []
        
        for img_path in images:
            label_name = img_path.stem + ".txt"
            label_path = labels_dir / label_name
            
            if not label_path.exists():
                missing_labels.append(img_path.name)
            else:
                # Kiểm tra định dạng nhãn
                with open(label_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    for line_num, line in enumerate(lines, 1):
                        parts = line.strip().split()
                        if len(parts) != 5:
                            invalid_labels.append((label_name, line_num, "Số lượng tham số không đúng (phải có 5: class_id, x, y, w, h)"))
                            continue
                            
                        try:
                            class_id = int(parts[0])
                            x, y, w, h = map(float, parts[1:5])
                            
                            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                                invalid_labels.append((label_name, line_num, "Tọa độ bounding box phải nằm trong khoảng [0, 1]"))
                                
                        except ValueError:
                            invalid_labels.append((label_name, line_num, "Định dạng số không hợp lệ"))
                            
        if missing_labels:
            print(f"❌ CẢNH BÁO: Tìm thấy {len(missing_labels)} ảnh không có file nhãn tương ứng (vd: {missing_labels[:3]}...).")
        
        if invalid_labels:
            print(f"❌ CẢNH BÁO: Tìm thấy lỗi trong {len(invalid_labels)} dòng nhãn:")
            for lbl, lnum, reason in invalid_labels[:5]: # Chỉ in 5 lỗi đầu để tránh spam
                print(f"  - File {lbl}, Dòng {lnum}: {reason}")
            if len(invalid_labels) > 5:
                print(f"  ... và {len(invalid_labels) - 5} lỗi khác.")
                
        if not missing_labels and not invalid_labels and len(images) > 0:
            print("✅ Dữ liệu hợp lệ.")
            
    print("\n" + "="*50)
    print("KẾT LUẬN")
    print(f"Tổng số ảnh: {total_images_all}")
    print(f"Tổng số nhãn: {total_labels_all}")
    
    if total_images_all == 0:
        print("⚠️ THÔNG BÁO: Dataset hiện đang trống. Hãy thêm ảnh và nhãn theo hướng dẫn trước khi huấn luyện.")
    else:
        print("Đã kiểm tra xong dataset.")
    print("="*50)

if __name__ == "__main__":
    # Lấy đường dẫn dataset dựa trên vị trí của file script này (tools/check_dataset.py)
    current_dir = Path(__file__).parent.absolute()
    project_root = current_dir.parent
    dataset_path = project_root / "dataset"
    
    check_dataset(dataset_path)
