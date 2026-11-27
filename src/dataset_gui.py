import os
import shutil
import random
from pathlib import Path
import customtkinter as ctk
from tkinter import filedialog, messagebox

from src.config import DATASET_DIR

class DatasetManagerWindow(ctk.CTkToplevel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.title("Quản lý Dataset - Thêm ảnh huấn luyện")
        self.geometry("700x500")
        self.minsize(600, 400)
        
        # Để cửa sổ luôn ở trên cùng (tuỳ chọn)
        self.attributes('-topmost', True)
        
        self.source_dir = None
        self.image_files = []
        self.label_files = []
        
        self.setup_ui()
        
    def setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)
        
        # Tiêu đề
        lbl_title = ctk.CTkLabel(self, text="CÔNG CỤ NHẬP DATASET TỰ ĐỘNG", font=ctk.CTkFont(size=18, weight="bold"))
        lbl_title.grid(row=0, column=0, pady=(15, 5))
        
        # Hướng dẫn
        instruction = (
            "Hướng dẫn:\n"
            "1. Bạn cần chuẩn bị một thư mục chứa tất cả ảnh và các file nhãn (.txt) vẽ bằng phần mềm (như MakeSense.ai).\n"
            "2. File ảnh và file nhãn phải CÙNG TÊN (VD: apple1.jpg và apple1.txt).\n"
            "3. Công cụ này sẽ tự động lấy ảnh & nhãn, chia tỷ lệ 80% Train - 20% Val và đưa vào đúng chuẩn YOLO."
        )
        lbl_instruction = ctk.CTkLabel(self, text=instruction, justify="left", text_color="gray70")
        lbl_instruction.grid(row=1, column=0, padx=20, pady=10, sticky="w")
        
        # Nút chọn thư mục
        frame_controls = ctk.CTkFrame(self, fg_color="transparent")
        frame_controls.grid(row=2, column=0, pady=10)
        
        self.btn_select_dir = ctk.CTkButton(frame_controls, text="1. Chọn thư mục nguồn", command=self.select_source_directory)
        self.btn_select_dir.grid(row=0, column=0, padx=10)
        
        self.btn_import = ctk.CTkButton(frame_controls, text="2. Bắt đầu Nhập Dataset", command=self.import_dataset, fg_color="green", hover_color="darkgreen")
        self.btn_import.grid(row=0, column=1, padx=10)
        self.btn_import.configure(state="disabled")
        
        # Bảng Log hiển thị trạng thái
        self.log_box = ctk.CTkTextbox(self)
        self.log_box.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="nsew")
        self.log_box.insert("0.0", "Chưa chọn thư mục nào...\n")
        
    def log(self, text):
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        
    def select_source_directory(self):
        # Tạm thời bỏ topmost để dialog hiện lên không bị che
        self.attributes('-topmost', False)
        directory = filedialog.askdirectory(title="Chọn thư mục chứa ảnh và file .txt")
        self.attributes('-topmost', True)
        
        if not directory:
            return
            
        self.source_dir = Path(directory)
        self.log(f"\nĐã chọn thư mục: {self.source_dir}")
        
        # Quét file
        valid_extensions = ['.jpg', '.jpeg', '.png']
        all_files = list(self.source_dir.iterdir())
        
        self.image_files = [f for f in all_files if f.is_file() and f.suffix.lower() in valid_extensions]
        
        if not self.image_files:
            self.log("❌ Không tìm thấy file ảnh nào trong thư mục này!")
            self.btn_import.configure(state="disabled")
            return
            
        self.log(f"✅ Tìm thấy {len(self.image_files)} file ảnh.")
        self.btn_import.configure(state="normal")
        
    def import_dataset(self):
        if not self.image_files:
            return
            
        self.btn_import.configure(state="disabled")
        self.btn_select_dir.configure(state="disabled")
        
        self.log("\n--- ĐANG XỬ LÝ ---")
        
        # Xáo trộn danh sách ảnh để chia ngẫu nhiên
        random.shuffle(self.image_files)
        
        # Tính toán tỷ lệ 80/20
        split_idx = int(len(self.image_files) * 0.8)
        train_imgs = self.image_files[:split_idx]
        val_imgs = self.image_files[split_idx:]
        
        self.log(f"Phân bổ: {len(train_imgs)} ảnh vào Train, {len(val_imgs)} ảnh vào Val.")
        
        # Đảm bảo thư mục tồn tại
        dirs = [
            DATASET_DIR / "images/train",
            DATASET_DIR / "images/val",
            DATASET_DIR / "labels/train",
            DATASET_DIR / "labels/val"
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            
        missing_labels = 0
        success_count = 0
        
        # Hàm copy file
        def process_split(img_list, split_name):
            nonlocal missing_labels, success_count
            for img_path in img_list:
                label_path = self.source_dir / (img_path.stem + ".txt")
                
                # Copy ảnh
                dest_img = DATASET_DIR / f"images/{split_name}" / img_path.name
                shutil.copy(str(img_path), str(dest_img))
                
                # Copy label nếu có
                dest_label = DATASET_DIR / f"labels/{split_name}" / label_path.name
                if label_path.exists():
                    shutil.copy(str(label_path), str(dest_label))
                    success_count += 1
                else:
                    # Tạo file txt trống nếu ảnh không có đối tượng nào
                    with open(dest_label, 'w') as f:
                        pass
                    missing_labels += 1
                    
        # Xử lý Train và Val
        process_split(train_imgs, "train")
        process_split(val_imgs, "val")
        
        self.log(f"\n✅ HOÀN TẤT!")
        self.log(f"- {success_count} ảnh có file nhãn đi kèm được sao chép thành công.")
        if missing_labels > 0:
            self.log(f"- ⚠️ Có {missing_labels} ảnh không có nhãn. Đã tự động tạo nhãn rỗng (ảnh nền).")
            
        self.log(f"\nDữ liệu đã nằm gọn gàng trong thư mục {DATASET_DIR.absolute()}")
        self.log("Bây giờ bạn có thể đóng cửa sổ này và tiến hành Huấn luyện!")
        
        self.btn_select_dir.configure(state="normal")
