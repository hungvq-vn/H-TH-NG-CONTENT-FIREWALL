# NGÀY 5 : cho code chạy để so sánh tốc độ giữa model gốc và model nén (quantization) . mục đích để xem có đáng để nén không , nếu nén mà tốc độ tăng gấp đôi thì rất đáng , còn nếu nén mà chỉ tăng 10% thì có khi không đáng vì nó có thể ảnh hưởng đến độ chính xác của model . còn nếu nén mà tốc độ tăng gấp 5 lần thì rất đáng vì nó sẽ giúp tiết kiệm tài nguyên và tăng hiệu suất của hệ thống .  
 
import time
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

print (" Đang chuẩn bị , vui lòng chờ ... ")

print("ĐANG KHỞI ĐỘNG CUỘC ĐUA (PHIÊN BẢN HARDCORE)...")
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = DistilBertTokenizer.from_pretrained(model_name)

# Model Gốc ( chỉ có cái distilbert mà không có  quantization )
model_original = DistilBertForSequenceClassification.from_pretrained(model_name)

# Model Nén ( dùng cái quantization và có cả distilbert )
model_quantized = torch.quantization.quantize_dynamic(
    model_original, {torch.nn.Linear}, dtype=torch.qint8
)

# Chuẩn bị dữ liệu đầu vào (Câu dài để thử thách)
text = "This is a test sentence . " * 20  # Nhân 20 lần lên cho câu thiệt dài
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)


# dùng hàm run_race này để chạy đua giữa 2 model
def run_race(model, name):
    print(f" {name} đang chạy...")
    
    # chạy 10 vòng để làm nóng máy
    #Khi mới chạy lần đầu, CPU/RAM cần thời gian để nạp thư viện, cấp phát bộ nhớ. Lần đầu luôn chậm nhất.
    #Ta chạy nháp 10 lần để mọi thứ ổn định, sau đó đo 100 lần sau mới chính xác.
    with torch.no_grad():
        for _ in range(10): model(**inputs)
        
    start = time.time()   # chỗ này là lưu lại thời gian bắt đầu
    # Chạy 100 vòng (Tăng số vòng lên)
    with torch.no_grad():
        for i in range(100):
            model(**inputs)
    end = time.time()     # chỗ này là lưu lại thời gian kết thúc
    total_time = end - start
    print(f"   -> Hoàn thành trong: {total_time:.4f} giây")
    return total_time

# chạy đua thử , bỏ vào hàm run_race
time_goc = run_race(model_original, "Model Gốc")
time_nen = run_race(model_quantized, "Model Nén")

toc_do = time_goc / time_nen  # Tính tốc độ nhanh hơn 
print("-" * 30)
print(f" KẾT QUẢ: Model Nén chạy NHANH HƠN {toc_do:.2f} lần!")
print("-" * 30)