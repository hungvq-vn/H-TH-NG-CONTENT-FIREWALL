# NGÀY SỐ 5 
# "CODE KHỎI TẠO MODEL : Áp dụng Dynamic Quantization (Int8) ngay tại hàm khởi tạo để tối ưu bộ nhớ." 

import torch # Gọi thư viện PyTorch. Đây là nền tảng để chạy các thuật toán nén model (Quantization)
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification #Đây là sự lựa chọn hoàn hảo cho bài toán "Tối ưu hiệu suất". 

class ToxicClassifier: #phân loại độc hại
    def __init__(self):
# cái distilbert-base-uncased-finetuned-sst-2-english được Hugging Face hub nó định nghĩa hoặc giới thiệu : là một model dùng để dựa vào hàng ngàn dữ liệu nó đã thu thập đc để đánh giá 1 câu là tích cực hay tiêu cực dựa trên xác suất
        model_name = "distilbert-base-uncased-finetuned-sst-2-english"   
        print(" Đang tải Model... (Chờ chút nha!)")
        
        # vì sao dùng self : tức là ở code 2 cái def init là cái def chính nó khai báo các cái biến chính và dùng self để mấy cái hàm phía dưới vẫn biết mấy cái khai báo trong def init là gì và vẫn goi ra dùng được . còn nếu không dùng self thì mấy cái kia nó chỉ tồn tại trong init và khi tới hàm khác ở trong class nó kh biết cái kia là gì .
        
        # hoặc nói 1 cách chuyên nghiệp thì : __init__ đóng vai trò là Constructor. Tại đây, ta khởi tạo các Instance Attributes (như self.model) để lưu trữ trạng thái của đối tượng. Nhờ từ khóa self, các thuộc tính này có Phạm vi (Scope) bao trùm toàn bộ Class, giúp các Methods khác (như predict) có thể truy cập và sử dụng chúng. Nếu không dùng self, chúng chỉ là Biến cục bộ (Local Variables) và sẽ bị hủy ngay khi __init__ chạy xong.

        #ai_tokenizer mình mở cái model name nãy mình gợi ở trên ra mình lấy cái bản dịch nghĩ của nó để cái này dịch thì cái ai_model hiểu được
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        # ai_model mình tiến hành cài model gốc (loại 32 ) 
        self.model = DistilBertForSequenceClassification.from_pretrained(model_name)
        
        # KỸ THUẬT QUANTIZATION (Ép kiểu dữ liệu để tăng tốc độ)
        # Chuyển đổi tính toán từ float32 (nặng) sang int8 (nhẹ)
        print(" Đang nén Model để tăng tốc độ...")
        self.quantized_model = torch.quantization.quantize_dynamic(
            self.model,          # Model gốc
            {torch.nn.Linear},   # Chỉ nén các lớp tuyến tính (chỗ tốn CPU nhất)
            dtype=torch.qint8    # Ép về kiểu số nguyên 8-bit
        )
        print(" AI đã sẵn sàng!")
    def predict(self, text):
        #  cái inputs = ai_tokenizer(text, return_tensors="pt", truncation=True, padding=True) này là nó đưa các dữ liệu vào cho thằng ai_tokenizer ( thằng này đang chứa từ điển , dùng để dịch cho ai_model hiểu ) , cái text là chứ gốc được đưa vào , sau đó nó sẽ cắt bỏ bằng  truncation=True để sao cho không quá 512 từ , sau đó nó thấy mấy từ không đều thì nó chèn thêm cho đủ đều bằng padding. rồi nó lại  biến nó thành định dạng PyTorch (return_tensors="pt")  vì cái này ai_model mới hiểu được rồi nó đưa cho inputs cầm . bây giờ trong thằng inputs thì nó sẽ chứ 2 cái 1 cái là nội dung từ và 1 cái là giấy hướng dẫn tới chỗ nào cần bỏ qua  không phải đọc vì có mấy chỗ thằng padding nó chèn 0 vào cho đủ đều ấy.
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True,
            max_length=512
        )

        # ta bắt AI không được lưu lại, chỉ cần làm và đưa ra đáp án là được . cái with tức là xong cái with này thì ra ngoài AI vẫn phải lưu lại như thường . sau đó đưa cái inputs vào cái ai_model đã được nén về 8 bit . rồi dùng ** để mở cái inputs ra vì ở trong nó có 2 cái là dữ liệu và bảng hướng dẫn đã nói ở trên để cho ai_model nó xử lý . sau đó nó trả kq ra outputs (sau khi xử lý xong thì thằng outputs nó sẽ chứ các điểm số thô (logits) vì thằng ai_model nó chưa biết phân loại đâu nó chỉ biết đưa ra điểm số thôi )
        with torch.no_grad():
            outputs = self.quantized_model(**inputs)
        
        # Sau khi có outputs rồi thì ta dùng hàm softmax để chuyển đổi các điểm số thô (logits) thành xác suất cho từng lớp.
        scores = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Lấy điểm số của nhãn "Độc hại" (Giả sử nhãn 0 là độc hại)
        toxic_score = scores[0][0].item() 
        
        # Trả về kết quả
        return {
            "text": text,
            "is_toxic": toxic_score > 0.5, # Nếu > 0.5 thì phán là Độc
            "score": toxic_score
        }

# --- PHẦN TEST THỬ (Nằm ngoài class) ---
if __name__ == "__main__":
    ai = ToxicClassifier()
    print(ai.predict("You are stupid"))
    print(ai.predict("I love you"))
