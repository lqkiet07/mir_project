# Nhận diện 12 Nhạc cụ (MIR 12-Instrument Studio)

Ứng dụng Web + REST API nhận diện đa nhãn **12 nhạc cụ hòa tấu (Việt Nam & Phương Tây)** thuộc dự án học phần CT227H (Trường CNTT&TT — Đại học Cần Thơ). Hệ thống hỗ trợ tải tệp âm thanh thật hoặc chọn nhanh 15 bản nhạc mẫu, đồng bộ sóng âm với dải thời điểm xuất hiện từng nhạc cụ, so sánh trực tiếp 2 mô hình và tra cứu hồ sơ âm nhạc học (hoạt động 100% ngoại tuyến, tùy chọn bật Trợ lý Gemini AI).

---

## 1. Phạm vi 12 nhạc cụ & Tính năng chính

| Nhóm | Nhạc cụ hỗ trợ |
| :--- | :--- |
| **Việt Nam & Á Đông (5 lớp)** | Đàn bầu (bản thu Việt Nam gốc), Đàn tranh *(đối chiếu Cổ tranh)*, Đàn nhị *(đối chiếu Nhị hồ)*, Đàn tỳ bà *(đối chiếu Pipa)*, Sáo trúc *(đối chiếu Địch tử)* |
| **Phương Tây (7 lớp)** | Đàn Piano, Guitar thùng, Đàn Violin, Đàn Cello, Sáo ngang (Flute), Kèn Saxophone, Kèn Trumpet |

- **Đầu vào linh hoạt:** Hỗ trợ `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac` (tối đa 30 MB/tệp) hoặc chọn 1 trong 15 bản phối mẫu có sẵn trong `data/preview_mixes/`.
- **Phân tích theo thời gian:** Hiển thị dạng sóng âm tương tác (nhấp tua bất kỳ giây nào) và các rãnh xác suất theo từng khung thời gian cho từng nhạc cụ.
- **So sánh mô hình:** Chạy song song Mô hình A & Mô hình B trên cùng một bản thu để đối chiếu tỷ lệ tin cậy và độ chênh lệch.
- **Tùy chỉnh nâng cao:** Điều chỉnh độ nhạy phát hiện (5 mức) và bật chế độ phân tích kỹ hơn (3-view TTA).
- **Giới thiệu âm nhạc học:** Tóm tắt hoàn toàn ngoại tuyến từ `data/knowledge_base.csv`, tùy chọn kết nối Gemini API để viết thuyết minh tự nhiên hơn.

---

## 2. Các mô hình tích hợp sẵn (Hold-out Test `n = 1,000`)

| Tên trên giao diện | Kiến trúc | mAP | Micro-F1 | Macro-F1 | Timeline từng giây |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Mô hình Tổng hợp (Khuyên dùng)** | Fusion `12×2` Conv-Simplex + Platt Scaling (`CRNN 04b + CNN14 04d`) | **88.19%** | **79.48%** | **79.80%** | Có |
| **Mô hình CNN14 (Chi tiết âm sắc)** | Pretrained AudioSet `Cnn14_16k` + BiGRU-SED | 86.59% | — | — | Có |
| **Mô hình CRNN (Phân tích nhanh)** | 4-Block Conv2D + 2-Layer BiGRU + Attention (`22.05 kHz`) | 84.48% | — | — | Tổng hợp cả bài |

> **Lưu ý học thuật:** 4 lớp Á Đông (`dan_nhi`, `dan_tranh`, `dan_ty_ba`, `sao_truc`) sử dụng bản ghi độc tấu tương đồng họ âm sắc từ bộ **ChMusic** (*Erhu, Guzheng, Pipa, Dizi*); riêng **Đàn bầu** (`dan_bau`) được huấn luyện trực tiếp từ các bản thu độc tấu Việt Nam gốc.

---

## 3. Yêu cầu hệ thống

- **Python 3.10 – 3.12** (hỗ trợ cả **CPU** và **GPU NVIDIA CUDA**; laptop 4 GB VRAM chạy mượt vì bộ suy luận luân chuyển từng fold).
- **Không cần cài Node.js để sử dụng:** Giao diện React + Vite đã được build sẵn trong `frontend/dist/`.
- *(Tùy chọn)* **FFmpeg** trong `PATH` nếu muốn tải lên các định dạng nén (`.mp3`, `.m4a`, `.ogg`, `.flac`). Nếu chỉ dùng 15 bản mẫu hoặc tệp `.wav` 16-bit PCM thì **không cần FFmpeg**.
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Ubuntu / Debian: `sudo apt update && sudo apt install -y ffmpeg`

---

## 4. Hướng dẫn cài đặt & khởi chạy từ Git

```powershell
# Bước 1: Clone repository
git clone https://github.com/lqkiet07/mir_project.git
cd mir_project

# Bước 2: Tạo và kích hoạt môi trường ảo Python (khuyên dùng)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Bước 3: Cài đặt thư viện
pip install -r requirements.txt
```

*(Tùy chọn cho máy có GPU NVIDIA)* Nếu `pip install torch` mặc định chỉ cài bản CPU, hãy cài PyTorch bản CUDA trước khi chạy hoặc cài lại bản phù hợp tại [pytorch.org](https://pytorch.org/get-started/locally/):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### Bước 4 (Bắt buộc): Bổ sung tệp trọng số mô hình (~630 MB)

Vì GitHub giới hạn **100 MB/tệp**, tệp trọng số `fusion_mir_12_fp16.pt` (~`629.89 MB`) **không đi kèm trong mã nguồn Git**.

1. Tải tệp **`fusion_mir_12_fp16.pt`** từ **GitHub Releases** của repo này (hoặc link Google Drive do nhóm cung cấp).
2. Đặt tệp vào đường dẫn:

```text
mir_project/weights/fusion_mir_12_fp16.pt
```

*(Hoặc lưu ở thư mục khác trên máy rồi copy `.env.example` thành `.env` và khai báo `MIR_BUNDLE_PATH=D:\duong_dan\toi\fusion_mir_12_fp16.pt`.)*

> Nếu chưa chép tệp `.pt`, web vẫn khởi động được nhưng sẽ hiện cảnh báo thiếu trọng số ở đầu trang và vô hiệu hóa nút **Nhận diện nhạc cụ** cho đến khi có tệp `.pt`.

### Bước 5: Chạy ứng dụng

```powershell
python run_app.py
```

Hoặc trên Windows chỉ cần **bấm đúp `start_app.bat`** (tự ưu tiên dùng `.venv\Scripts\python.exe` nếu có). Ứng dụng sẽ khởi chạy tại **`http://127.0.0.1:8000`** và tự mở trình duyệt.

Tham số dòng lệnh tùy chọn:

```powershell
python run_app.py --host 0.0.0.0 --port 8080 --no-browser
```

---

## 5. Cấu trúc thư mục

```text
mir_project/
├── run_app.py                  # Điểm khởi chạy FastAPI + Uvicorn + tự mở trình duyệt
├── start_app.bat               # Khởi chạy 1 nhấp chuột trên Windows (ưu tiên .venv)
├── requirements.txt            # Danh sách thư viện Python cho vận hành
├── .env.example                # Mẫu cấu hình tùy chọn (MIR_BUNDLE_PATH, GEMINI_API_KEY, PORT)
├── backend/
│   ├── app.py                  # FastAPI REST API & phục vụ SPA tĩnh (cache-safe)
│   ├── config.py               # Quản lý đường dẫn & biến môi trường an toàn
│   ├── audio_io.py             # Kiểm tra đuôi tệp, giải mã FFmpeg (shell=False), tính waveform
│   ├── knowledge.py            # Đọc hồ sơ 12 nhạc cụ & thông tin đối chiếu ChMusic
│   ├── explainer.py            # Tổng hợp thuyết minh Offline & Gemini REST fallback an toàn
│   ├── schemas.py              # Pydantic contracts dùng chung
│   └── models/
│       ├── base.py             # Giao diện trừu tượng BaseInstrumentPredictor
│       ├── mir_predictor.py    # Bộ suy luận CRNN + CNN14 + Platt + SLSQP
│       ├── fusion_adapters.py  # Adapter chia sẻ 1 bundle trong RAM (có thread lock)
│       ├── registry.py         # Đăng ký danh sách mô hình hiển thị trên Web
│       └── custom_template.py  # Mẫu Adapter ~30 dòng cho thành viên nhóm cắm mô hình mới
├── data/
│   ├── knowledge_base.csv      # Tri thức âm nhạc học 12 nhạc cụ
│   ├── audio_config.json       # Danh sách 12 nhãn & tham số âm thanh
│   ├── thresholds_cnn14.json   # Ngưỡng tối ưu riêng nhánh CNN14
│   ├── thresholds_crnn.json    # Ngưỡng tối ưu riêng nhánh CRNN
│   └── preview_mixes/          # 15 bản thu mẫu (.wav, 1.89 MB) thử nhanh trực tiếp
├── weights/
│   └── .gitkeep                # Đặt tệp fusion_mir_12_fp16.pt tại đây
├── frontend/
│   ├── dist/                   # Bản build React/Vite sẵn sàng chạy ngay không cần Node.js
│   └── src/                    # Mã nguồn React + TypeScript + CSS Dark Studio
└── tests/
    ├── test_backend_core.py    # Unit test độc lập (chạy được cả khi chưa có file .pt)
    └── test_api_integration.py # Integration test FastAPI đầy đủ (yêu cầu file .pt)
```

---

## 6. Tùy chọn cấu hình Trợ lý Gemini AI

Ứng dụng mặc định chạy **100% ngoại tuyến** (nút **Trợ lý AI** có chấm màu hổ phách). Để bật viết lời giới thiệu tự nhiên bằng Gemini:
- **Cách 1 (tạm theo phiên):** Bấm nút **Trợ lý AI** ở góc trên bên phải giao diện Web và dán mã khóa Gemini API (khóa chỉ lưu trên trình duyệt của phiên đó, không ghi xuống đĩa).
- **Cách 2 (mặc định máy chủ):** Copy `.env.example` thành `.env` rồi điền `GEMINI_API_KEY=AIza...` (ứng dụng chỉ đọc từ `.env` hoặc biến `MIR_GEMINI_API_KEY` để tránh nhầm biến hệ thống khác).

---

## 7. Hướng dẫn thành viên nhóm: Cắm thêm mô hình mới (không cần sửa React)

Khi các thành viên train xong mô hình khác (`.pt`, `.joblib`, `.pkl`...):
1. Copy `backend/models/custom_template.py` thành một file mới (ví dụ `backend/models/my_model_adapter.py`), cài đặt `predict_wav()` trả về xác suất theo chuẩn `BaseInstrumentPredictor`.
2. Đăng ký thêm dòng `reg.register(...)` trong `backend/models/registry.py` (`load_default_registry()`).
3. Chạy lại `python run_app.py` — mô hình mới sẽ tự động hiện trong menu chọn mô hình và chế độ **So sánh mô hình**.

---

## 8. API Endpoints chính

- `GET /api/health` — Kiểm tra trạng thái backend, số lượng mô hình đã nạp, FFmpeg, Gemini.
- `GET /api/models` — Danh sách mô hình đã đăng ký trong `ModelRegistry`.
- `GET /api/samples` & `GET /api/samples/{sample_id}/audio` — Danh sách & audio 15 bài mẫu.
- `GET /api/knowledge` — Dữ liệu tri thức 12 nhạc cụ.
- `POST /api/predict` — Nhận diện trên 1 mô hình (`file` hoặc `sample_id`, `model_id`, `threshold_offset`, `use_tta`).
- `POST /api/compare` — Chạy đối chiếu song song 2 mô hình (`model_a_id`, `model_b_id`).

---

## 9. Kiểm thử & Phát triển giao diện

```powershell
# Chạy kiểm tra tổng hợp 1 lệnh (build frontend nếu có node_modules + pytest + quét secret)
.\check.ps1

# Chạy unit test nhanh (không cần tệp trọng số .pt)
pytest tests/test_backend_core.py -v

# Chạy toàn bộ test (yêu cầu đã đặt fusion_mir_12_fp16.pt)
pytest tests -v
```

Khi cần chỉnh sửa mã nguồn giao diện React trong `frontend/src/` (yêu cầu Node.js 18+):

```powershell
cd frontend
npm install
npm run build
```

Sau khi build xong, FastAPI sẽ tự động phục vụ bản mới nhất trong `frontend/dist/`.

---

## 10. Xử lý sự cố thường gặp

- **Menu mô hình báo `Chưa có mô hình (thiếu file trọng số)`:** Kiểm tra lại tên tệp và vị trí `weights/fusion_mir_12_fp16.pt` (~630 MB) hoặc đường dẫn `MIR_BUNDLE_PATH` trong `.env`.
- **Tải file `.mp3 / .m4a` bị lỗi không giải mã được:** Máy chưa có `ffmpeg` trong `PATH` (xem lệnh cài ở mục 3) hoặc thử đổi sang file `.wav`.
- **Trình duyệt không nhận giao diện mới sau khi `git pull`:** Nhấn `Ctrl + F5` (tải lại bỏ qua cache trình duyệt).
- **Cổng `8000` đang bận:** Chạy đổi cổng bằng `python run_app.py --port 8080`.
