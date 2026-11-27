import sys
from pathlib import Path

# Đặt encoding cho stdout trên Windows để in tiếng Việt (nếu chạy qua console)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Thêm thư mục gốc vào đường dẫn để Python có thể import từ src/
project_root = str(Path(__file__).parent.absolute())
if project_root not in sys.path:
    sys.path.append(project_root)

import customtkinter as ctk
from src.gui import FruitDetectionApp

def main():
    # Thiết lập giao diện
    ctk.set_appearance_mode("Dark")  # Có thể chọn "System", "Dark", "Light"
    ctk.set_default_color_theme("blue")  # Các nút bấm có màu xanh dương
    
    # Khởi chạy ứng dụng
    app = FruitDetectionApp()
    app.mainloop()

if __name__ == "__main__":
    main()
