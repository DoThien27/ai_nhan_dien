import os
import time
import threading
from pathlib import Path
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
import cv2
import numpy as np

from src.detector import YOLOFruitDetector
from src.result_processor import ResultProcessor
from src.config import DEFAULT_MODEL_PATH
from src.dataset_gui import DatasetManagerWindow
from src.training_gui import TrainingManagerWindow

class FruitDetectionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI Fruit Detection - YOLO")
        self.geometry("1100x700")
        self.minsize(900, 600)
        
        # Cấu hình grid chính
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Trạng thái ứng dụng
        self.current_image_path = None
        self.original_image_cv = None
        self.annotated_image_cv = None
        self.detector = None
        self.is_processing = False

        self.setup_ui()
        
        # Khởi tạo mô hình trong luồng phụ để không treo giao diện lúc khởi động
        self.status_label.configure(text="Trạng thái: Đang tải mô hình YOLO...")
        threading.Thread(target=self.load_model_thread, daemon=True).start()

    def setup_ui(self):
        # 1. Khu vực điều khiển (Cột bên trái)
        self.control_frame = ctk.CTkFrame(self, width=250)
        self.control_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        self.logo_label = ctk.CTkLabel(self.control_frame, text="Quản lý Chức năng", font=ctk.CTkFont(size=18, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 20))
        
        self.btn_select = ctk.CTkButton(self.control_frame, text="Chọn ảnh", command=self.select_image)
        self.btn_select.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        self.btn_detect = ctk.CTkButton(self.control_frame, text="Nhận diện", command=self.start_detection)
        self.btn_detect.grid(row=2, column=0, padx=20, pady=10, sticky="ew")
        self.btn_detect.configure(state="disabled") # Vô hiệu hóa cho đến khi có ảnh
        
        self.btn_clear = ctk.CTkButton(self.control_frame, text="Xóa kết quả", command=self.clear_results)
        self.btn_clear.grid(row=3, column=0, padx=20, pady=10, sticky="ew")
        
        self.btn_save = ctk.CTkButton(self.control_frame, text="Lưu ảnh kết quả", command=self.save_image)
        self.btn_save.grid(row=4, column=0, padx=20, pady=10, sticky="ew")
        self.btn_save.configure(state="disabled")
        
        self.btn_dataset = ctk.CTkButton(self.control_frame, text="Quản lý Dataset", command=self.open_dataset_manager, fg_color="#E67E22", hover_color="#D35400")
        self.btn_dataset.grid(row=5, column=0, padx=20, pady=10, sticky="ew")
        
        self.btn_train = ctk.CTkButton(self.control_frame, text="Huấn luyện AI", command=self.open_training_manager, fg_color="#8E44AD", hover_color="#732D91")
        self.btn_train.grid(row=6, column=0, padx=20, pady=10, sticky="ew")
        
        self.btn_exit = ctk.CTkButton(self.control_frame, text="Thoát", command=self.destroy, fg_color="red", hover_color="darkred")
        self.btn_exit.grid(row=7, column=0, padx=20, pady=(20, 10), sticky="ew")
        
        # Khu vực hiển thị Trạng thái & Kết quả văn bản (Cột trái, phía dưới)
        self.result_text_box = ctk.CTkTextbox(self.control_frame, height=200)
        self.result_text_box.grid(row=8, column=0, padx=10, pady=10, sticky="nsew")
        self.result_text_box.insert("0.0", "Kết quả nhận diện sẽ hiển thị tại đây...\n")
        self.result_text_box.configure(state="disabled")
        
        self.status_label = ctk.CTkLabel(self.control_frame, text="Trạng thái: Sẵn sàng", text_color="orange")
        self.status_label.grid(row=9, column=0, padx=10, pady=10)

        # 2. Khu vực hiển thị ảnh (Cột bên phải)
        self.display_frame = ctk.CTkFrame(self)
        self.display_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 10), pady=10)
        self.display_frame.grid_columnconfigure(0, weight=1)
        self.display_frame.grid_columnconfigure(1, weight=1)
        self.display_frame.grid_rowconfigure(1, weight=1)
        
        # Tiêu đề cột ảnh
        ctk.CTkLabel(self.display_frame, text="Ảnh Gốc", font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=0, pady=5)
        ctk.CTkLabel(self.display_frame, text="Ảnh Kết Quả", font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=1, pady=5)
        
        # Khung chứa ảnh gốc
        self.original_img_label = ctk.CTkLabel(self.display_frame, text="Chưa có ảnh gốc", bg_color="gray20")
        self.original_img_label.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        
        # Khung chứa ảnh kết quả
        self.result_img_label = ctk.CTkLabel(self.display_frame, text="Chưa có kết quả", bg_color="gray20")
        self.result_img_label.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")

    def load_model_thread(self):
        try:
            self.detector = YOLOFruitDetector(DEFAULT_MODEL_PATH)
            self.detector.load_model()
            self.update_status("Trạng thái: Đã tải mô hình xong. Hãy chọn ảnh.", "green")
        except Exception as e:
            self.update_status("Trạng thái: Lỗi tải mô hình!", "red")
            messagebox.showwarning("Cảnh báo mô hình", 
                f"Không thể tải mô hình YOLO từ '{DEFAULT_MODEL_PATH}'.\n"
                "Nếu bạn chưa có mô hình, hãy đặt file yolov8n.pt vào thư mục models/.\n\n"
                f"Lỗi chi tiết: {str(e)}")

    def update_status(self, text, color="white"):
        # Cập nhật an toàn từ luồng phụ
        self.after(0, lambda: self.status_label.configure(text=text, text_color=color))

    def update_textbox(self, text):
        def _update():
            self.result_text_box.configure(state="normal")
            self.result_text_box.delete("0.0", "end")
            self.result_text_box.insert("0.0", text)
            self.result_text_box.configure(state="disabled")
        self.after(0, _update)

    def select_image(self):
        if self.is_processing:
            return
            
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return
            
        self.current_image_path = file_path
        
        # Đọc ảnh để lấy bản nháp hiển thị
        try:
            img_array = np.fromfile(file_path, np.uint8)
            self.original_image_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if self.original_image_cv is None:
                raise ValueError("Không thể đọc định dạng ảnh này.")
                
            self.display_image_on_ui(self.original_image_cv, self.original_img_label)
            
            # Xóa kết quả cũ
            self.result_img_label.configure(image=None, text="Chưa có kết quả")
            self.annotated_image_cv = None
            self.btn_save.configure(state="disabled")
            
            self.btn_detect.configure(state="normal")
            self.update_status("Trạng thái: Đã tải ảnh. Bấm 'Nhận diện' để bắt đầu.", "white")
            self.update_textbox("Hãy bấm Nhận diện...")
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể tải ảnh: {str(e)}")

    def display_image_on_ui(self, cv_img, target_label):
        # Chuyển đổi màu từ BGR (OpenCV) sang RGB (Pillow)
        img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        # Lấy kích thước khung hiển thị (đợi UI update để có kích thước thật)
        self.update_idletasks()
        frame_w = self.display_frame.winfo_width() // 2 - 20
        frame_h = self.display_frame.winfo_height() - 40
        
        if frame_w <= 10 or frame_h <= 10:
            frame_w, frame_h = 400, 500 # Default fallback
            
        # Sử dụng ctk.CTkImage để tự động hiển thị mượt mà
        ctk_image = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(frame_w, frame_h))
        
        target_label.configure(image=ctk_image, text="")
        target_label.image = ctk_image # Giữ tham chiếu

    def start_detection(self):
        if self.detector is None or self.detector.model is None:
            messagebox.showerror("Lỗi", "Mô hình chưa được tải thành công. Vui lòng kiểm tra lại thư mục models/.")
            return
            
        if self.current_image_path is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
            
        self.is_processing = True
        self.btn_detect.configure(state="disabled")
        self.btn_select.configure(state="disabled")
        self.update_status("Trạng thái: Đang xử lý ảnh...", "yellow")
        
        # Chạy trong luồng phụ
        threading.Thread(target=self.detection_thread, daemon=True).start()

    def detection_thread(self):
        start_time = time.time()
        try:
            # Predict
            annotated_img, detections = self.detector.predict(self.current_image_path)
            self.annotated_image_cv = annotated_img
            
            # Xử lý kết quả text
            processor = ResultProcessor()
            processed_data = processor.process(detections)
            text_result = processor.format_for_display(processed_data)
            
            end_time = time.time()
            process_time = end_time - start_time
            text_result += f"\n\nThời gian xử lý: {process_time:.2f}s"
            
            # Cập nhật UI
            self.after(0, lambda: self.display_image_on_ui(self.annotated_image_cv, self.result_img_label))
            self.update_textbox(text_result)
            self.update_status("Trạng thái: Nhận diện thành công!", "green")
            self.after(0, lambda: self.btn_save.configure(state="normal"))
            
        except Exception as e:
            self.update_status("Trạng thái: Có lỗi xảy ra!", "red")
            self.after(0, lambda: messagebox.showerror("Lỗi nhận diện", str(e)))
        finally:
            self.is_processing = False
            self.after(0, lambda: self.btn_detect.configure(state="normal"))
            self.after(0, lambda: self.btn_select.configure(state="normal"))

    def clear_results(self):
        if self.is_processing:
            return
        self.original_img_label.configure(image=None, text="Chưa có ảnh gốc")
        self.result_img_label.configure(image=None, text="Chưa có kết quả")
        self.current_image_path = None
        self.original_image_cv = None
        self.annotated_image_cv = None
        
        self.btn_detect.configure(state="disabled")
        self.btn_save.configure(state="disabled")
        self.update_textbox("Kết quả nhận diện sẽ hiển thị tại đây...\n")
        
        if self.detector and self.detector.model:
            self.update_status("Trạng thái: Sẵn sàng", "white")
        else:
            self.update_status("Trạng thái: Thiếu mô hình!", "red")

    def save_image(self):
        if self.annotated_image_cv is None:
            return
            
        file_path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            title="Lưu ảnh kết quả",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")]
        )
        if file_path:
            try:
                # Sử dụng cv2.imencode để hỗ trợ đường dẫn tiếng Việt trên Windows
                ext = Path(file_path).suffix
                is_success, im_buf_arr = cv2.imencode(ext, self.annotated_image_cv)
                if is_success:
                    im_buf_arr.tofile(file_path)
                    messagebox.showinfo("Thành công", f"Đã lưu ảnh tại: {file_path}")
                else:
                    raise Exception("Lỗi mã hóa ảnh.")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể lưu ảnh: {str(e)}")

    def open_dataset_manager(self):
        if hasattr(self, 'dataset_window') and self.dataset_window is not None and self.dataset_window.winfo_exists():
            self.dataset_window.focus()
        else:
            self.dataset_window = DatasetManagerWindow(self)

    def open_training_manager(self):
        if hasattr(self, 'training_window') and self.training_window is not None and self.training_window.winfo_exists():
            self.training_window.focus()
        else:
            self.training_window = TrainingManagerWindow(self)
