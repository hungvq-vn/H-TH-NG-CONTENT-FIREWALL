import os
from dotenv import load_dotenv

# Nạp biến từ file .env vào RAM
load_dotenv()

class Settings:
    # Lấy PORT, nếu không có thì mặc định 8000
    PORT = int(os.getenv("PORT", 8000))
    
    # Lấy MODEL_NAME. Nếu thiếu thì trả về None để tí nữa check lỗi
    MODEL_NAME = os.getenv("MODEL_NAME")

settings = Settings() # tạo thằng settings để gọi ra dùng

# Validation (Kiểm tra dữ liệu đầu vào)
if not settings.MODEL_NAME:
    raise ValueError(" Lỗi : Chưa cấu hình MODEL_NAME trong file .env. Vui lòng kiểm tra ngay!")