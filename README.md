# Nhận diện 12 Nhạc cụ (MIR 12-Instrument Studio)

Ứng dụng Web + API nhận diện đa nhãn **12 nhạc cụ (Việt Nam & Phương Tây)**: hỗ trợ kéo thả file `.wav / .mp3 / .m4a / .ogg / .flac`, đồng bộ sóng âm với dải thời điểm xuất hiện từng nhạc cụ, so sánh trực tiếp 2 mô hình và tra cứu thông tin âm nhạc học (chạy hoàn toàn ngoại tuyến, tùy chọn bật Trợ lý Gemini AI).

## 1. Yêu cầu môi trường
- **Python 3.10+** (có hỗ trợ GPU CUDA hoặc chạy CPU đều được; không cần cài Node.js vì giao diện React đã build sẵn trong `frontend/dist/`).
- *(Tùy chọn)* **FFmpeg** trong `PATH` nếu muốn tải trực tiếp file nén `.mp3 / .m4a / .ogg / .flac` (file `.wav` chạy trực tiếp không cần FFmpeg).

## 2. Cài đặt & khởi chạy nhanh

```powershell
# 1. Cài các thư viện Python cần thiết
pip install -r requirements.txt

# 2. Đặt file trọng số mô hình (~630 MB, tải riêng ngoài Git) vào:
#    weights/fusion_mir_12_fp16.pt
#    (Hoặc copy .env.example -> .env và điền đường dẫn vào MIR_BUNDLE_PATH=...)

# 3. Khởi động ứng dụng (tự mở trình duyệt tại http://127.0.0.1:8000)
python run_app.py
```

Trên Windows, sau khi đã có thư viện và file trọng số, chỉ cần bấm đúp **`start_app.bat`**.

> **Lưu ý về file trọng số `fusion_mir_12_fp16.pt`:** Vì dung lượng ~630 MB vượt quá giới hạn 100 MB/file của GitHub nên file `.pt` không nằm trong repo Git. Nếu thiếu file này, giao diện Web vẫn mở được nhưng chưa có mô hình nhận diện trong danh sách cho đến khi bạn chép file vào `weights/` (hoặc trỏ `MIR_BUNDLE_PATH` trong `.env`).

- **Tùy chọn bật Trợ lý Gemini AI:** Copy `.env.example` thành `.env` rồi điền `GEMINI_API_KEY=...`, hoặc bấm nút **Trợ lý AI** ở góc phải giao diện Web (khóa chỉ giữ tạm trong phiên trình duyệt). Nếu bỏ trống, ứng dụng tự động dùng bản tóm tắt sẵn có từ `data/knowledge_base.csv`.

## 3. Kiểm thử nhanh

```powershell
pytest tests -v
```

## 4. Hướng dẫn cho thành viên nhóm: Cắm thêm mô hình mới (không cần sửa React)

Backend dùng kiến trúc **Adapter + Registry** trong `backend/models/`. Khi có mô hình mới (`.pt` hoặc `.joblib`), chỉ cần 2 bước:

1. Mở **`backend/models/custom_template.py`** làm mẫu, tạo class mới kế thừa `BaseInstrumentPredictor` (nạp file model của bạn và trả về đúng cấu trúc chuẩn `probs`, `thresholds`, `frame_timeline`).
2. Đăng ký class đó trong **`backend/models/registry.py`** (`load_default_registry()`).

Khởi động lại `python run_app.py` — mô hình mới sẽ **tự động xuất hiện trong menu chọn mô hình & chế độ So sánh mô hình** mà không phải sửa code frontend.

## 5. Chỉnh sửa giao diện React (chỉ khi phát triển frontend)

```powershell
cd frontend
npm install
npm run build
```

Sau khi `npm run build` hoàn tất, FastAPI sẽ tự động phục vụ bản `frontend/dist/` mới nhất.
