# Quick Start Guide - Bắt Đầu Nhanh

Hướng dẫn bắt đầu trong 5 phút! ⚡

## 🚀 Cài đặt & Chạy

### 1. Chuẩn bị Dữ liệu

Đặt file CSV vào thư mục `data/labeled_data/`:

**Yêu cầu cột:**
- `review` hoặc `text` - Nội dung review
- `corrected_reviews` - Text đã sửa (hoặc bỏ qua nếu không có)
- `label` - Nhãn: `NEG`, `NEU`, `POS`

**Ví dụ:**
```csv
review,corrected_reviews,label
"Rất thích!","Rất thích!",POS
"Không tốt","Không tốt",NEG
"Được thôi","Được thôi",NEU
```

### 2. Cài Đặt Packages

```bash
# Tạo virtual environment (optional)
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Cài đặt dependencies
pip install -r requirements.txt
```

### 3. Huấn Luyện Mô Hình

```bash
# Chạy training
python -m src.train --feature-method tfidf --model-type svm --save-models
```

**Kỳ vọng:**
- Thời gian: 5-15 phút tùy dataset
- Output: Models lưu vào `models/`
- Visualizations: PDF vào `outputs/`

### 4. Dự Đoán

```bash
# Dự đoán từ dòng lệnh
python -m src.predict "Sản phẩm rất tốt!" --probabilities

# Output:
# Prediction: POS
# Probabilities:
#   POS: 0.9245
#   NEU: 0.0632
#   NEG: 0.0123
```

---

## 📊 Các Lệnh Thường Dùng

### Huấn Luyện
```bash
# Cơ bản
python -m src.train

# Với xử lý class imbalance
python -m src.train --handle-imbalance

# Với từ điển + tối ưu hyperparameters
python -m src.train --use-dictionary --tune-hyperparams

# Chỉ Naive Bayes + BoW (nhanh)
python -m src.train --feature-method bow --model-type nb
```

### Dự Đoán
```bash
# Chế độ interactive
python -m src.predict

# Một text
python -m src.predict "Text cần phân loại"

# Batch CSV
python -m src.predict --input-file test.csv --output-file results.csv

# Hiển thị xác suất
python -m src.predict "Text" --probabilities
```

---

## 📁 File Quan Trọng

| File | Mục đích |
|------|---------|
| `src/config.py` | ⚙️ Cấu hình toàn bộ |
| `src/train.py` | 🚀 Chạy training |
| `src/predict.py` | 🔮 Chạy prediction |
| `data/labeled_data/` | 📊 Dữ liệu |
| `models/` | 💾 Mô hình đã save |
| `outputs/` | 📈 Kết quả & visualization |

---

## 🎯 Workflow Điển Hình

```
1. Chuẩn bị CSV files
        ↓
2. Chạy training
        ↓
3. Xem kết quả (outputs/*.pdf)
        ↓
4. Sử dụng mô hình để predict
        ↓
5. Tích hợp vào ứng dụng
```

---

## 💡 Tips Nhanh

### Cải thiện Độ Chính xác
1. Sử dụng TF-IDF thay vì BoW
2. Thử SVM thay vì Naive Bayes
3. Xử lý class imbalance: `--handle-imbalance`
4. Tune hyperparameters: `--tune-hyperparams`

### Tăng Tốc độ
1. Dùng BoW thay vì TF-IDF
2. Dùng Naive Bayes thay vì SVM
3. Giảm feature dimension

### Debug
- Xem log: `cat outputs/training.log`
- Kiểm tra data: Mở `data/labeled_data/*.csv`
- Test predict: `python -m src.predict "test"`

---

## ❓ FAQ Nhanh

**Q: Tôi cần GPU không?**
- ❌ Không (BoW/TF-IDF + SVM)
- ✅ Có (PhoBERT)

**Q: Dữ liệu cần bao nhiêu?**
- Tối thiểu: 300-500 mẫu
- Tốt: 1000+ mẫu
- Tuyệt: 5000+ mẫu

**Q: Model nào tốt nhất?**
- Nhanh: BoW + NB
- Cân bằng: TF-IDF + SVM
- Tốt nhất: PhoBERT + SVM

**Q: Tôi có thể custom được không?**
- ✅ Có, xem `USAGE_EXAMPLES.md` và `PROJECT_STRUCTURE.md`

---

## 🔗 Liên Kết

- 📖 [README.md](README.md) - Tài liệu đầy đủ
- 📚 [USAGE_EXAMPLES.md](USAGE_EXAMPLES.md) - Ví dụ chi tiết
- 📐 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) - Kiến trúc
- 📁 [src/](src/) - Source code

---

**Xong! Giờ có thể bắt đầu huấn luyện! 🎉**

```bash
python -m src.train --feature-method tfidf --model-type svm --save-models
```
