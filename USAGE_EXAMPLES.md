# Ví dụ Sử dụng Chi tiết

Tài liệu này cung cấp các ví dụ thực tế sử dụng hệ thống phân loại cảm xúc.

## 📖 Mục lục
1. [Huấn luyện Mô hình](#huấn-luyện-mô-hình)
2. [Dự đoán Cảm xúc](#dự-đoán-cảm-xúc)
3. [So sánh Mô hình](#so-sánh-mô-hình)
4. [Xử lý Dữ liệu](#xử-lý-dữ-liệu-đầu-vào)
5. [Tích hợp trong Code](#tích-hợp-trong-code)

---

## 🎓 Huấn luyện Mô hình

### Ví dụ 1: Huấn luyện cơ bản (Quick Start)

```bash
python -m src.train \
    --feature-method tfidf \
    --model-type svm \
    --save-models
```

**Output:**
```
2024-01-15 10:30:45 - root - INFO - ============================================================
2024-01-15 10:30:45 - root - INFO - VIETNAMESE SENTIMENT CLASSIFICATION - TRAINING PIPELINE
2024-01-15 10:30:45 - root - INFO - ============================================================
2024-01-15 10:30:50 - root - INFO - ✓ Data loaded successfully
2024-01-15 10:31:15 - root - INFO - ✓ BoW vectorizer fitted with 5000 features
2024-01-15 10:31:30 - root - INFO - ✓ SVM training complete
2024-01-15 10:31:35 - root - INFO - SVM F1-Score: 0.8324
2024-01-15 10:31:40 - root - INFO - ✓ TRAINING COMPLETED SUCCESSFULLY
```

### Ví dụ 2: Huấn luyện với Xử lý Class Imbalance

```bash
python -m src.train \
    --feature-method tfidf \
    --model-type svm \
    --handle-imbalance \
    --save-models
```

**Giải thích:**
- `--handle-imbalance`: Sử dụng SMOTE để tạo mẫu nhân tạo
- Giúp cân bằng số lượng mẫu giữa các class

### Ví dụ 3: Huấn luyện với Tuning Hyperparameters

```bash
python -m src.train \
    --feature-method tfidf \
    --model-type svm \
    --tune-hyperparams \
    --handle-imbalance \
    --save-models
```

**Note:** Mất thời gian lâu hơn (có thể 5-10 phút) nhưng có thể tăng độ chính xác

### Ví dụ 4: Huấn luyện với Từ điển Tiếng Việt

```bash
python -m src.train \
    --feature-method tfidf \
    --model-type svm \
    --use-dictionary \
    --handle-imbalance \
    --save-models
```

**Lợi ích:**
- Loại bỏ các từ không quen/spam
- Giảm kích thước feature space
- Tăng tốc độ huấn luyện

### Ví dụ 5: Huấn luyện Naive Bayes + BoW (Nhanh)

```bash
python -m src.train \
    --feature-method bow \
    --model-type nb \
    --save-models
```

**Thích hợp cho:**
- Kiểm tra nhanh
- Dataset nhỏ
- Máy tính cấu hình thấp

---

## 🔮 Dự đoán Cảm xúc

### Ví dụ 1: Dự đoán Từ Dòng Lệnh

```bash
python -m src.predict \
    "Sản phẩm này rất tuyệt vời, giao hàng nhanh!" \
    --feature-method tfidf \
    --model-type svm
```

**Output:**
```
INFO - Loading tfidf_svm model...
INFO - ✓ Model loaded successfully
INFO - Prediction: POS
```

### Ví dụ 2: Dự đoán với Xác suất (Confidence)

```bash
python -m src.predict \
    "Chất lượng khá tạm được" \
    --feature-method tfidf \
    --model-type svm \
    --probabilities
```

**Output:**
```
Text: Chất lượng khá tạm được
Prediction: NEU

Probabilities:
  NEU: 0.6542
  POS: 0.2831
  NEG: 0.0627
```

### Ví dụ 3: Dự đoán Batch từ CSV

Chuẩn bị file `test_data.csv`:
```csv
id,text,date
1,Sản phẩm tốt,2024-01-15
2,Không thích,2024-01-15
3,Bình thường,2024-01-15
```

Chạy:
```bash
python -m src.predict \
    --input-file test_data.csv \
    --output-file predictions_result.csv \
    --text-column text \
    --feature-method tfidf \
    --model-type svm
```

**Output:** `predictions_result.csv`
```csv
id,text,date,predicted_sentiment
1,Sản phẩm tốt,2024-01-15,POS
2,Không thích,2024-01-15,NEG
3,Bình thường,2024-01-15,NEU
```

### Ví dụ 4: Chế độ Interactive (Tương tác)

```bash
python -m src.predict \
    --feature-method tfidf \
    --model-type svm \
    --probabilities
```

**Sử dụng:**
```
Interactive Prediction Mode (type 'quit' to exit)
==================================================

Enter text: Rất thích sản phẩm này
Prediction: POS
Probabilities:
  POS: 0.9145
  NEU: 0.0721
  NEG: 0.0134

Enter text: quit
```

---

## 📊 So sánh Mô hình

### Python Script: So sánh Tất cả Phương pháp

```python
from src.data_loader import DataLoader
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator
import logging

logging.basicConfig(level=logging.INFO)

# Load data
loader = DataLoader()
df, texts, labels = loader.prepare_data()

# Preprocess
preprocessor = TextPreprocessor()
processed_texts = preprocessor.process_batch(texts)

# Test different combinations
results = {}
feature_methods = ['bow', 'tfidf']
model_types = ['nb', 'svm']

for feature_method in feature_methods:
    for model_type in model_types:
        print(f"\n{'='*50}")
        print(f"Testing {feature_method.upper()} + {model_type.upper()}")
        print('='*50)
        
        # Extract features
        extractor = FeatureExtractor()
        X = extractor.extract_features(processed_texts, method=feature_method)
        
        # Train and evaluate
        trainer = ModelTrainer()
        X_train, X_test, y_train, y_test = trainer.split_data(X, labels)
        
        if model_type == 'nb':
            model = trainer.train_naive_bayes(X_train, y_train)
        else:
            model = trainer.train_svm(X_train, y_train, kernel='linear')
        
        metrics = trainer.evaluate(model, X_test, y_test)
        
        key = f"{feature_method}_{model_type}"
        results[key] = metrics
        
        print(f"F1-Score: {metrics['f1_score']:.4f}")

# Compare results
print(f"\n{'='*50}")
print("COMPARISON")
print('='*50)

sorted_results = sorted(results.items(), 
                       key=lambda x: x[1]['f1_score'], 
                       reverse=True)

for rank, (name, metrics) in enumerate(sorted_results, 1):
    print(f"{rank}. {name:15} - F1: {metrics['f1_score']:.4f}")

# Visualize
evaluator = Evaluator()
evaluator.plot_model_comparison(
    {k: {'f1_score': v['f1_score']} for k, v in results.items()},
    save_name='full_comparison'
)
```

---

## 📥 Xử lý Dữ liệu Đầu vào

### Ví dụ 1: Load Từ Multiple CSV Files

```python
from src.data_loader import DataLoader
from pathlib import Path

loader = DataLoader()

# Tự động nạp tất cả *.csv files
df, texts, labels = loader.prepare_data(csv_pattern="*.csv")

print(f"Total samples: {len(df)}")
print(f"Label distribution:\n{labels.value_counts()}")
```

### Ví dụ 2: Làm sạch Dữ liệu

```python
from src.data_loader import DataLoader

loader = DataLoader()

# Load raw data
raw_df = loader.load_csv_files()

print(f"Before cleaning: {len(raw_df)} rows")

# Clean
cleaned_df = loader.clean_data(
    raw_df,
    drop_columns=['id', 'user_id'],
    required_columns=['corrected_reviews', 'label']
)

print(f"After cleaning: {len(cleaned_df)} rows")
```

### Ví dụ 3: Tiền xử lý Tùy chỉnh

```python
from src.preprocessor import TextPreprocessor, load_dictionary

preprocessor = TextPreprocessor(use_spelling_correction=False)

# Load custom stopwords
custom_stopwords = {'test', 'demo', 'example'}

# Normalize a single text
text = "Đây là một <b>ví dụ</b> test! 😊 https://example.com"
normalized = preprocessor.normalize_text(text)
print(f"Normalized: {normalized}")

# Tokenize
tokens = preprocessor.tokenize_text(normalized)
print(f"Tokens: {tokens}")

# Load Vietnamese dictionary
dictionary = load_dictionary('./dictionary/words.txt')

# Filter and remove stopwords
filtered = preprocessor.filter_by_dictionary(tokens, dictionary)
print(f"Filtered: {filtered}")

# Remove stopwords
result = preprocessor.remove_stopwords(' '.join(t for seg in filtered for t in seg))
print(f"Final: {result}")
```

---

## 🔧 Tích hợp trong Code

### Ví dụ 1: Class Wrapper (Hướng đối tượng)

```python
from src.predict import SentimentPredictor

class SentimentAnalyzer:
    """Wrapper class for sentiment analysis"""
    
    def __init__(self):
        self.predictor = SentimentPredictor(
            feature_method='tfidf',
            model_name='svm'
        )
        self.sentiment_map = {
            'POS': 'positive',
            'NEU': 'neutral',
            'NEG': 'negative'
        }
    
    def analyze(self, text: str):
        """Analyze sentiment of text"""
        pred, proba = self.predictor.predict(text, return_probabilities=True)
        
        return {
            'sentiment': self.sentiment_map[pred],
            'label': pred,
            'confidence': max(proba.values()) if proba else None,
            'scores': proba
        }
    
    def analyze_batch(self, texts):
        """Analyze batch of texts"""
        results = []
        for text in texts:
            results.append(self.analyze(text))
        return results


# Usage
analyzer = SentimentAnalyzer()

# Single text
result = analyzer.analyze("Sản phẩm rất tốt!")
print(result)
# Output: {'sentiment': 'positive', 'label': 'POS', 'confidence': 0.92, 'scores': {...}}

# Batch
reviews = [
    "Tốt lắm",
    "Không thích",
    "Bình thường"
]
results = analyzer.analyze_batch(reviews)
for review, result in zip(reviews, results):
    print(f"{review}: {result['sentiment']}")
```

### Ví dụ 2: Flask API

```python
from flask import Flask, request, jsonify
from src.predict import SentimentPredictor

app = Flask(__name__)
predictor = SentimentPredictor(
    feature_method='tfidf',
    model_name='svm'
)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for sentiment prediction"""
    try:
        data = request.json
        text = data.get('text')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        pred, proba = predictor.predict(text, return_probabilities=True)
        
        return jsonify({
            'text': text,
            'sentiment': pred,
            'probabilities': proba
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        data = request.json
        texts = data.get('texts', [])
        
        predictions, _ = predictor.predict(texts)
        
        return jsonify({
            'texts': texts,
            'predictions': predictions
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

**Sử dụng:**
```bash
# Start API
python flask_api.py

# Test endpoint
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Sản phẩm tốt"}'

# Response
{
  "sentiment": "POS",
  "text": "Sản phẩm tốt",
  "probabilities": {"POS": 0.91, "NEU": 0.07, "NEG": 0.02}
}
```

### Ví dụ 3: Pandas Integration

```python
import pandas as pd
from src.predict import SentimentPredictor

# Load data
df = pd.read_csv('reviews.csv')

# Initialize predictor
predictor = SentimentPredictor(feature_method='tfidf', model_name='svm')

# Apply to DataFrame
df['sentiment'] = df['review_text'].apply(
    lambda x: predictor.predict(x)[0]
)

# Get statistics
print(df['sentiment'].value_counts())
print(df.groupby('sentiment').size().plot(kind='bar'))

# Save results
df.to_csv('reviews_with_sentiment.csv', index=False)
```

---

## 🎯 Tips & Tricks

### Tăng Tốc độ Xử lý

```bash
# Giảm feature dimension
python -m src.train \
    --feature-method tfidf \
    --model-type svm \
    --save-models
# Max features sẽ tự động set thành 5000
```

### Cải thiện Độ Chính xác

```bash
# 1. Sử dụng feature tốt nhất
python -m src.train \
    --feature-method tfidf \
    --model-type svm \
    --tune-hyperparams \
    --handle-imbalance

# 2. Thử PhoBERT (nếu GPU available)
python -m src.train \
    --feature-method phobert \
    --model-type svm
```

### Debug Dữ liệu

```python
from src.data_loader import DataLoader
from src.preprocessor import TextPreprocessor

loader = DataLoader()
df, texts, labels = loader.prepare_data()

# Kiểm tra phân phối
print(labels.value_counts())

# Xem mẫu
print(f"Sample text: {texts[0]}")
print(f"Sample label: {labels.iloc[0]}")

# Kiểm tra null values
print(df.isnull().sum())
```

---

## 📞 Hỗ trợ

Nếu gặp vấn đề:
1. Kiểm tra `outputs/training.log`
2. Xem README.md
3. Chạy với `--debug` flag

---

**Chúc bạn sử dụng thành công! 🚀**
