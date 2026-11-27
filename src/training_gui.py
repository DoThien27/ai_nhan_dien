import sys
import os
import subprocess
import threading
import customtkinter as ctk
from tkinter import messagebox
from pathlib import Path

class TrainingManagerWindow(ctk.CTkToplevel):
    def __init__(self, master=None):
        super().__init__(master)
        
        self.title("Huấn luyện Mô hình AI")
        self.geometry("800x600")
        self.minsize(700, 500)
        
        # Nếu master tồn tại, lấy thuộc tính để luôn hiển thị trên cùng (tuỳ chọn)
        self.transient(master)
        self.grab_set()
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        self.process = None
        self.is_training = False
        
        self.setup_ui()
        
    def setup_ui(self):
        # Khu vực điều khiển
        control_frame = ctk.CTkFrame(self)
        control_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=10)
        control_frame.grid_columnconfigure(1, weight=1) # Đẩy frame tham số và nút ra hai bên
        
        title_label = ctk.CTkLabel(control_frame, text="Huấn luyện YOLOv8", font=ctk.CTkFont(size=15, weight="bold"))
        title_label.grid(row=0, column=0, padx=10, pady=10, sticky="w")
        
        # Cấu hình tham số
        params_frame = ctk.CTkFrame(control_frame, fg_color="transparent")
        params_frame.grid(row=0, column=1, padx=10, sticky="e")
        
        ctk.CTkLabel(params_frame, text="Epochs:").grid(row=0, column=0, padx=(5, 2))
        self.entry_epochs = ctk.CTkEntry(params_frame, width=45)
        self.entry_epochs.insert(0, "10")
        self.entry_epochs.grid(row=0, column=1, padx=(0, 10))
        
        ctk.CTkLabel(params_frame, text="Batch:").grid(row=0, column=2, padx=(5, 2))
        self.entry_batch = ctk.CTkEntry(params_frame, width=45)
        self.entry_batch.insert(0, "8")
        self.entry_batch.grid(row=0, column=3, padx=(0, 10))
        
        buttons_frame = ctk.CTkFrame(control_frame, fg_color="transparent")
        buttons_frame.grid(row=0, column=2, padx=10, pady=10, sticky="e")
        
        self.btn_start = ctk.CTkButton(buttons_frame, text="Bắt đầu", fg_color="#27AE60", hover_color="#2ECC71", width=100, command=self.start_training)
        self.btn_start.pack(side="left", padx=5)
        
        self.btn_stop = ctk.CTkButton(buttons_frame, text="Dừng", fg_color="#C0392B", hover_color="#E74C3C", state="disabled", width=60, command=self.stop_training)
        self.btn_stop.pack(side="left", padx=5)
        
        # Khu vực log console
        log_frame = ctk.CTkFrame(self)
        log_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(0, weight=1)
        
        self.log_textbox = ctk.CTkTextbox(log_frame, wrap="word", font=ctk.CTkFont(family="Consolas", size=12))
        self.log_textbox.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.log_textbox.insert("0.0", "Hệ thống đã sẵn sàng.\nBấm 'Bắt đầu Huấn luyện' để tự động chạy tiến trình huấn luyện AI (sẽ áp dụng thông số epochs và batch_size trong config.py).\n")
        self.log_textbox.configure(state="disabled")

    def append_log(self, text):
        def _update():
            self.log_textbox.configure(state="normal")
            self.log_textbox.insert("end", text)
            self.log_textbox.see("end")
            self.log_textbox.configure(state="disabled")
        self.after(0, _update)

    def start_training(self):
        if self.is_training:
            return
            
        try:
            epochs = int(self.entry_epochs.get())
            batch = int(self.entry_batch.get())
        except ValueError:
            messagebox.showerror("Lỗi Nhập Liệu", "Vui lòng nhập số nguyên hợp lệ cho Epochs và Batch size!")
            return
            
        confirm = messagebox.askyesno("Xác nhận", "Tiến trình huấn luyện có thể mất nhiều thời gian và làm máy tính của bạn hoạt động công suất cao. Bạn có chắc chắn muốn bắt đầu?")
        if not confirm:
            return
            
        self.is_training = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        
        self.log_textbox.configure(state="normal")
        self.log_textbox.delete("0.0", "end")
        self.log_textbox.insert("end", "Đang khởi động tiến trình huấn luyện...\n")
        self.log_textbox.configure(state="disabled")
        
        # Lấy file train_yolo.py tương đối so với thư mục gốc dự án
        project_root = Path(__file__).parent.parent.absolute()
        script_path = project_root / "train_yolo.py"
        
        # Tạo luồng chạy subprocess để không treo GUI
        threading.Thread(target=self.run_subprocess, args=(script_path, project_root, epochs, batch), daemon=True).start()

    def run_subprocess(self, script_path, cwd, epochs, batch):
        try:
            # Chạy file train_yolo.py với cờ --auto để bỏ qua input() và các tham số
            cmd = [
                sys.executable, str(script_path), 
                "--auto", 
                "--epochs", str(epochs), 
                "--batch-size", str(batch)
            ]
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE,
                text=True,
                cwd=str(cwd),
                bufsize=1,
                universal_newlines=True,
                encoding='utf-8'
            )
            
            # Đọc từng dòng log từ process
            for line in iter(self.process.stdout.readline, ''):
                self.append_log(line)
                
            self.process.stdout.close()
            return_code = self.process.wait()
            
            if return_code == 0:
                self.append_log("\n✅ TIẾN TRÌNH HUẤN LUYỆN ĐÃ HOÀN TẤT THÀNH CÔNG.\n")
            else:
                self.append_log(f"\n❌ TIẾN TRÌNH ĐÃ DỪNG LẠI HOẶC BỊ LỖI (Code: {return_code}).\n")
                
        except Exception as e:
            self.append_log(f"\n❌ LỖI KHỞI CHẠY TIẾN TRÌNH: {str(e)}\n")
            
        finally:
            self.is_training = False
            self.process = None
            self.after(0, lambda: self.btn_start.configure(state="normal"))
            self.after(0, lambda: self.btn_stop.configure(state="disabled"))

    def stop_training(self):
        if self.process and self.is_training:
            confirm = messagebox.askyesno("Cảnh báo", "Bạn có chắc muốn ép buộc dừng quá trình huấn luyện? Tiến trình hiện tại sẽ bị hủy bỏ.")
            if confirm:
                self.append_log("\n⚠️ ĐANG DỪNG TIẾN TRÌNH...\n")
                self.process.terminate()
                self.process = None
                
    def destroy(self):
        if self.is_training and self.process:
            self.process.terminate()
        super().destroy()
