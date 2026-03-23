# CONTENT FIREWALL SYSTEM

> **Dự án Bootcamp Backend AI**: Hệ thống Microservices tự động phát hiện và ngăn chặn nội dung độc hại, sử dụng kiến trúc phân tầng (Layered Architecture) và Caching hiệu suất cao.

![System Architecture](./architecture-diagram.png)
_(Sơ đồ luồng xử lý dữ liệu: Client -> Gateway -> Cache -> AI Service)_

---

## 1. Giới thiệu (Overview)

Hệ thống được thiết kế để giải quyết bài toán **Moderation** (Kiểm duyệt nội dung) trên các nền tảng mạng xã hội lớn. Thay vì phụ thuộc vào con người, hệ thống sử dụng **AI (Deep Learning)** để đọc hiểu ngữ nghĩa và tự động chặn các bình luận tiêu cực, công kích hoặc spam.

### ✨ Điểm nổi bật:

- **Microservices:** Tách biệt Gateway (Node.js) và AI Engine (Python) chạy độc lập.
- **High Performance:** Tích hợp Caching Layer giúp giảm thời gian phản hồi từ **300ms** xuống **< 10ms**.
- **Clean Code:** Tuân thủ các nguyên tắc thiết kế SOLID và Layered Architecture.

---

## 2. Quyết định Kiến trúc (Architecture Decisions)

Tại sao dự án lại tách thành 2 Services riêng biệt?

| Thành phần          | Công nghệ                | Lý do lựa chọn (Technical Decision)                                                                                                                                                                  |
| :------------------ | :----------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Gateway Service** | **Node.js (TypeScript)** | Node.js có kiến trúc _Non-blocking I/O_, cực kỳ mạnh mẽ để xử lý hàng ngàn kết nối đồng thời. Đóng vai trò "cửa ngõ", thực hiện Validation và Caching nhanh chóng trước khi vào xử lý nặng.          |
| **AI Service**      | **Python (FastAPI)**     | Python là ngôn ngữ số 1 cho AI/Data. Sử dụng thư viện _Pytorch/Transformers_ để chạy Model nặng. Việc tách riêng giúp tác vụ tính toán của AI không làm treo (block) luồng nhận request của Gateway. |
| **Communication**   | **HTTP / REST**          | Giao thức chuẩn để kết nối giữa Gateway và AI Service.                                                                                                                                               |

---

## 3. Công nghệ sử dụng (Tech Stack)

### Backend & Gateway

- **Runtime:** Node.js (v16+)
- **Language:** TypeScript
- **Framework:** Express.js
- **Validation:** Joi / Class-validator
- **Documentation:** Swagger UI

### AI Core Service

- **Language:** Python 3.9
- **Framework:** FastAPI
- **AI Model:** DistilBERT (HuggingFace Transformers)
- **Optimization:** Dynamic Quantization (Int8)

### Infrastructure

- **Caching:** Redis / In-memory Cache
- **DevOps:** Docker
- **Testing:** Jest (Unit Test), k6 (Stress Test)

---

## 4. Báo cáo Hiệu năng (Performance Benchmark)

Kết quả kiểm thử chịu tải (Stress Test) với 100 Request đồng thời:

- ** Kịch bản Cold Start (Không Cache):**
  - Thời gian phản hồi: `300ms - 500ms` / request.
  - **Vấn đề:** Phải chạy mô hình AI nặng cho từng request.

- ** Kịch bản Hot Hit (Có Cache):**
  - Thời gian phản hồi: `1ms - 5ms` / request.
  - **Hiệu quả:** Tốc độ tăng gấp **~50 lần**.

---

## 5. Cấu trúc Dự án (Project Structure)

Hệ thống bao gồm 2 Services chạy song song:

```text
Projects/
├── ai-firewall-service/       # [Python] AI Microservice
│   ├── main.py                # Entry point & API
│   ├── ai_engine.py           # Logic xử lý AI & Model
│   └── requirements.txt       # Danh sách thư viện
│
└── ContentFirewall/           # [Node.js] Gateway Service
    ├── src/
    │   ├── controllers/       # Tiếp nhận Request
    │   ├── services/          # Logic nghiệp vụ (Cache, gọi AI)
    │   └── routes/            # Định nghĩa API
    ├── tests/                 # Unit Tests
    ├── architecture-diagram.png
    └── README.md              # Tài liệu kỹ thuật bạn đang đọc
```

## 6. Hướng dẫn Cài đặt (Installation)

Để chạy dự án, bạn cần mở 2 cửa sổ Terminal (một cho AI Service, một cho Gateway).

### BƯỚC 1: Khởi chạy AI Service (Python)

Mở Terminal số 1 và chạy lệnh:

```bash
# Di chuyển ra ngoài và vào thư mục AI
cd ../ai-firewall-service

# Cài đặt thư viện
pip install -r requirements.txt

# Chạy Server
python -m uvicorn main:app --reload --port 8000
# Đảm bảo đang ở thư mục ContentFirewall
cd ../ContentFirewall

# Cài đặt thư viện Node.js
npm install

# Chạy Server ở chế độ Developer
npm run dev
{
  "text": "Kiểm tra thử nội dung",
  "userId": "user1"
}
Thực hiện bởi: [VÕ QUANG HÙNG]
```
