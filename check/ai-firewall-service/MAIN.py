import logging  # Thư viện ghi nhật ký hệ thống , dùng cái này thay cho print để dễ quản lý hơn 
from contextlib import (
    asynccontextmanager,
)  # Thư viện để quản lý vòng đời (Bật/Tắt) ứng dụng

import torch
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import (
    run_in_threadpool,
)  # cái này giúp fast api chạy hàm đồng bộ trong luồng riêng
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import settings  # Import cấu hình từ file config.py

# region [GHI CHÚ: CẤU HÌNH LOGGING]
# %(asctime)s : Thời gian (2023-10-25 14:30:00)
# %(levelname)s: Mức độ (INFO, ERROR...)
# %(message)s : Nội dung muốn nói
# %(name)s : Tên file đang chạy (giúp biết lỗi từ file nào)
# endregion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(name)s] - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),  # In ra màn hình (Terminal thường tự hiểu UTF-8)
        logging.FileHandler(
            "file_main.txt", mode="a", encoding="utf-8"
        ),  # Lưu file BẮT BUỘC phải có utf-8
    ],
)

logger = logging.getLogger(__name__)  # cái này là gán để tí nữa mình gọi nó ra để dùng

# region [GHI CHÚ: GIẢI THÍCH MODEL]
# cái distilbert-base-uncased-finetuned-sst-2-english được Hugging Face hub nó định nghĩa hoặc giới thiệu : là một model dùng để dựa vào hàng ngàn dữ liệu nó đã thu thập đc để đánh giá 1 câu là tích cực hay tiêu cực dựa trên xác suất
# Lấy từ file .env thông qua config.py , cái này là tên model mình sẽ dùng . vì sao  code ở main nó được setup chỉ để cho cái model này mà thôi . nên cái model này phải được giữ nguyên mà nhỉ ?  nếu sau này minh muốn đổi model khác xịn hơn thì chỉ cần đổi trong file .env thôi , nhưng quan trọng là model mới (nó phải xịn hơn ) đó phải cùng chức năng với model cũ (cùng phân loại cảm xúc ) thì mới dùng đc .
# endregion
MODEL_NAME = settings.MODEL_NAME

# Thay vì để biến rời rạc, ta dùng một cái kho chứa (Dictionary) để quản lý
# Nó thay thế cho ai_model = None và ai_tokenizer = None

ml_models = {}


# region [GHI CHÚ: LIFESPAN & TẢI MODEL]
# @asynccontextmanager :Nó định nghĩa hàm lifespan không phải hàm bình thường mà nó là 1 hàm đặc biệt chuyên dùng để chia hàm làm 2 nửa: Mở màn và Kết thúc (nhờ lệnh yield)
# cái async là có cho hay vì cái @asynccontextmanager này nó bắt hàm nào là phải có async
# đầu tiên nó dùng info để thông báo
# sau đó nó ném vào try để tránh lỗi là khi mình đang tải cái model gốc về lỡ nó có lỗi gì còn tránh được ( đây là lỗi lớn nhất cần tránh )
# sau đó thì ở cái ai_tokenizer mình mở cái model name nãy mình gợi ở trên ra mình lấy cái bản dịch nghĩ của nó để cái này dịch thì cái ai_model hiểu được
# sau đó mình tiến hành cài model gốc (loại 32 ) cái try là dùng để chặn lỗi ở chỗ này , mình cài hết cái model gốc về lọc cmt các thứ mình cài hết luôn
# sau đó mình tiến hành chuyển nó về dạng 8 bit cho nhẹ hơn sau đó gán vào ai model để nó đi xử lý
# endregion


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Đang tải model AI và tokenizer...")

    # Ném vào try để tránh lỗi là khi mình đang tải cái model gốc về lỡ nó có lỗi gì còn tránh được ( đây là lỗi lớn nhất cần tránh )
    try:
        # Dùng ai_tokenizer để truy cập vào địa chỉ MODEL_NAME. Nó sẽ tải đúng bộ từ điển thích hợp về để dịch văn bản thành dãy số mà model hiểu được.
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        # Ta dùng AutoModel để tải Model gốc về RAM. Lúc này model đang ở dạng số thực 32-bit (Float32), chứa đầy đủ trí tuệ nhưng rất nặng nề.
        model_goc = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

        # Tiếp theo ta sẽ nén model gốc từ 32-bit về 8-bit để giảm dung lượng và tăng tốc độ xử lý.
        quantized_model = torch.quantization.quantize_dynamic(
            model_goc, {torch.nn.Linear}, dtype=torch.qint8
        )

        # Lưu vào kho chứa chung
        ml_models["model"] = quantized_model
        ml_models["tokenizer"] = tokenizer

        logger.info("Tải model AI (được nén về 8bit) và tokenizer thành công.")
    except Exception as e:
        logger.error(f"Lỗi khi tải model AI hoặc tokenizer: {e}")

    yield  # ĐIỂM DỪNG: Code tạm dừng tại đây để Server hoạt động. Khi nào tắt Server thì nó mới chạy tiếp xuống dưới

    # region [GHI CHÚ: GIẢI THÍCH YIELD VÀ DỌN DẸP]
    ## giải thích thêm về chỗ này : cái yield này nó chạy 1 mạch từ trên tới dòng này là nó dừng tại đây nó đi ra ngoài nó thực hiện mấy dòng code bên ngoài hàm khi nào xong thì nó quay lại nó xử lý nốt phần còn lại của hàm ở phía dưới này
    # endregion

    # Dọn dẹp khi tắt server
    ml_models.clear()


# Gắn lifespan vào app
app = FastAPI(
    lifespan=lifespan
)  # Này là nó yêu cầu cái vòng đời của cái app phải là vòng đời được làm ở hàm trên.


# Định nghĩa dữ liệu đầu vào cho API
class CommentInput(BaseModel):
    comment_text: str


def predict_logic(text: str) -> tuple:
    """
    Hàm này nhận vào 1 câu text, trả về kết quả:
    - Label: 'POSITIVE' (Tích cực) hoặc 'NEGATIVE' (Tiêu cực)
    - Score: Độ tin cậy (Ví dụ: 0.99 tức là 99%)
    """
    # Lấy model và tokenizer từ kho chứa ra dùng
    ai_model = ml_models.get("model")
    ai_tokenizer = ml_models.get("tokenizer")

    #  Kiểm tra lợ may model chưa tải xong mà đã gọi hàm thì sao?
    if ai_model is None or ai_tokenizer is None:
        logger.error("AI chưa sẵn sàng! Vui lòng đợi model tải xong.")
        return None, None

    # region [GHI CHÚ: TOKENIZER]
    # vậy nó là như này : cái inputs = ai_tokenizer(text, return_tensors="pt", truncation=True, padding=True) này là nó đưa các dữ liệu vào cho thằng ai_tokenizer ( thằng này đang chứa từ điển , dùng để dịch cho ai_model hiểu ) , cái text là chứ gốc được đưa vào , sau đó nó sẽ cắt bỏ bằng  truncation=True để sao cho không quá 512 từ , sau đó nó thấy mấy từ không đều thì nó chèn thêm cho đủ đều bằng padding. rồi nó lại  biến nó thành định dạng PyTorch (return_tensors="pt")  vì cái này ai_model mới hiểu được rồi nó đưa cho inputs cầm . bây giờ trong thằng inputs thì nó sẽ chứ 2 cái 1 cái là nội dung từ và 1 cái là giấy hướng dẫn tới chỗ nào cần bỏ qua  không phải đọc vì có mấy chỗ thằng padding nó chèn 0 vào cho đủ đều ấy.
    # endregion
    inputs = ai_tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    # region [GHI CHÚ: SUY LUẬN AI]
    # ta bắt AI không được lưu lại, chỉ cần làm và đưa ra đáp án là được . cái with tức là xong cái with này thì ra ngoài AI vẫn phải lưu lại như thường , còn trong cái with thì ta kh cho nó lưu . sau đó đưa cái inputs vào cái ai_model đã được nén về 8 bit . rồi dùng ** để mở cái inputs ra vì ở trong nó có 2 cái là dữ liệu và bảng hướng dẫn đã nói ở trên để cho ai_model nó xử lý . sau đó nó trả kq ra outputs (sau khi xử lý xong thì thằng outputs nó sẽ chứ các điểm số thô (logits) vì thằng ai_model nó chưa biết phân loại đâu nó chỉ biết đưa ra điểm số thôi )
    # endregion

    with torch.no_grad():
        outputs = ai_model(**inputs)

    # Sau khi có outputs rồi thì ta dùng hàm softmax để chuyển đổi các điểm số thô (logits) thành xác suất cho từng lớp.
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

    # tức là cái probs nó đưa ra 2 số là % có tổng là 100% rồi . sau đó mình đưa cái số lơn hơn và vị trí lớn hơn gán cho thằng score với index .

    # Lấy nhãn (label) có xác suất cao nhất và điểm số tương ứng
    score, index = torch.max(
        probs, dim=-1
    )  # dùng dim -1 thay vì 1 vì nó lấy từ cuối lấy lên , dùng có thay đổi thì vẫn ok

    # region [GHI CHÚ: TRẢ VỀ KẾT QUẢ]
    # Quy đổi số 0, 1 thành chữ cho người dùng dễ hiểu
    # Khi nào tính toán xong xuôi hết rồi, muốn lấy con số ra để in ấn, báo cáo hoặc dùng như bình thường thì phải thêm đuôi .item() để chuyển từ Ngôn ngữ AI sang Ngôn ngữ Python đời thường
    # endregion
    labels_map = ["NEGATIVE", "POSITIVE"]
    predicted_label = labels_map[index.item()]  # Lấy nhãn tương ứng
    confidence = score.item()  # Lấy điểm số tin cậy

    return predicted_label, confidence


@app.post("/predict")
# đối với các việc kiểu gì cũng phải chờ thì nên dùng async. nếu việc đó chờ không cần động tay thì để nguyên còn việc tính lớn CPU thì dùng threadpool
async def predict_endpoint(input_data: CommentInput) -> dict :  #cái dict này là kiểu dữ liệu trả về của hàm này , nó sẽ trả về 1 cái dict chứa label và score
    """
    API nhận vào JSON: {"comment_text": "I love you"}
    Trả về JSON: {"label": "POSITIVE", "score": 0.9998}
    """
    #  Lấy nội dung text từ nội dung người dùng gửi lên
    txt = input_data.comment_text

    #  Kiểm tra an toàn: Nếu người dùng gửi tin nhắn rỗng thì báo lỗi ngay
    if (
        not txt or not txt.strip()
    ):  # cái strip là để bỏ khoảng trắng 2 đầu đi . nếu họ spam dấu cách cũng có thể phát hiện được
        raise HTTPException(
            status_code=400, detail="Vui lòng nhập nội dung comment!"
        )  # 400 là lỗi do người dùng gửi dữ liệu không đúng

    # region [GHI CHÚ: GỌI AI]
    #  Gọi hàm xử lý AI (Hàm predict_logic mình vừa viết ở trên)
    # QUAN TRỌNG: Vì AI chạy nặng (CPU bound), ta dùng run_in_threadpool
    # để đẩy nó sang luồng riêng, giúp server không bị đơ nếu có nhiều người gọi cùng lúc.
    # endregion

    label, confidence = await run_in_threadpool(predict_logic, txt)

    # kiểm tra nếu hàm logic trả về None (do load model AI chưa xong ) thì báo lỗi 503
    if label is None:
        raise HTTPException(
            status_code=503,
            detail="Hệ thống AI đang khởi động, vui lòng thử lại sau giây lát.",
        )

    #  Trả kết quả cuối cùng (JSON)
    return {
        "label": label,  # Kết quả: POSITIVE hoặc NEGATIVE
        "score": round(confidence, 4),  # Độ tin cậy (làm tròn 4 số lẻ cho đẹp)
        "content": txt,  # Gửi lại nội dung gốc để đối chiếu (tùy chọn)
    }

# region [ LUỒNG XỬ LÝ CỦA 1 YÊU CẦU ĐƯỢC GỬI VÀO ]

# 1. khởi động 
#    -tải Tokenizer ( bộ dịch nghĩa ) và Model gốc (Float32) từ Hugging Face Hub khi ứng dụng khởi động. 
#    - sau đó nén về dạng 8bit nhẹ hơn để tăng tốc độ xử lý và tiết kiệm tài nguyên. 
#    - lưu Model + tokenizer vào biến toàn cục `ml_models` để dùng lại , tránh load lại nhiều lần.
#    - tới đây thì chờ yêu cầu được gửi tới 

# 2. nhận yêu cầu từ bên node js gửi qua : 
#    -yêu cầu được gửi tới . Pydantic (Class CommentInput) tự động kiểm tra kiểu dữ liệu.
#    - Nếu dữ liệu sai -> Trả lỗi 422 ngay lập tức ( lỗi 4xx là do người dùng gửi dữ liệu sai kiểu )
#    - Nếu dữ liệu rỗng -> Code kiểm tra và trả lỗi 400 

# 3. luồng xử lý cho AI :
#    - Vì AI Model chạy tốn CPU (CPU-bound) nên nếu chạy trực tiếp sẽ làm đơ server .
#    - Giải pháp: Dùng run_in_threadpool để đẩy việc tính toán sang một luồng (Thread) riêng biệt ( vì không thì nó sẽ chiếm hết chỗ chạy làm treo chương trình ).
#    - Main Thread của FastAPI vẫn rảnh tay để nhận các yêu cầu đầu vào khác .

# 4. AI suy luận và xử lý đầu ra :
#    - tokenizer: Mã hóa văn bản thành các con số , nó dịch văn bản mà AI trả lại thành dãy số mà model hiểu được .
#    - Model (INT8): Tính toán ma trận, trả về điểm số thô (Logits).
#    - Softmax: Chuyển đổi Logits thành xác suất % (0.0 đến 1.0).
#    - Argmax: Chọn nhãn (Label) có xác suất cao nhất.
#
# 5. trả lại kết quả cho khách hàng :
#    - Đóng gói Label, Score và Content vào JSON .
#    - Trả về khách hàng với Status 200 OK.

# endregion