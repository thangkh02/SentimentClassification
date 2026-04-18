"""
Configuration file for Vietnamese Sentiment Classification project
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DICT_DIR = PROJECT_ROOT / "dictionary"

# Data paths
TRAIN_DATA_DIR = DATA_DIR / "labeled_data"
DICTIONARY_PATH = DICT_DIR / "words.txt"

# Model paths
BOW_NB_MODEL = MODELS_DIR / "bow_nb_model.pkl"
BOW_SVM_MODEL = MODELS_DIR / "bow_svm_model.pkl"
TFIDF_NB_MODEL = MODELS_DIR / "tfidf_nb_model.pkl"
TFIDF_SVM_MODEL = MODELS_DIR / "tfidf_svm_model.pkl"
BOW_VECTORIZER = MODELS_DIR / "bow_vectorizer.pkl"
TFIDF_VECTORIZER = MODELS_DIR / "tfidf_vectorizer.pkl"

# Vectorizer paths
PHOBERT_TOKENIZER = MODELS_DIR / "phobert_tokenizer"
PHOBERT_MODEL = MODELS_DIR / "phobert_model"

# VnCoreNLP
VNCORENLP_DIR = PROJECT_ROOT / "vncorenlp"

# Label mapping
LABEL_MAPPING = {'NEG': 0, 'NEU': 1, 'POS': 2}
LABEL_REVERSE_MAPPING = {v: k for k, v in LABEL_MAPPING.items()}
CLASS_LABELS = ['NEG', 'NEU', 'POS']

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
RANDOM_SEED = 42

# Text preprocessing parameters
MIN_TOKEN_LENGTH = 2
MAX_SEQUENCE_LENGTH = 512

# Stopwords for Vietnamese
STOPWORDS = {
    "ai", "ai_ai", "ai_nấy", "ai_đó", "ai_lại", "ai_ngờ", "ạ", "ak", "ah", "anh", "anh_chị", "anh_chị_em", "anh_em", 
    "ba", "bao_giờ", "bao_lâu", "bao_nhiêu", "bằng", "bên", "bởi", "bởi_vì", "bởi_vậy", "bức", "cho", "cho_nên", "chung", 
    "chị", "em", "chúng", "chúng_ta", "chúng_tôi", "chứ", "các", "cái", "cần", "có_thể", "cùng", "của", "cứ", "cứ_như", 
    "do", "do_vì", "do_vậy", "dưới", "gì", "gì_đó", "gần", "họ", "khi", "khoảng", "kể_cả", "là", "làm", "lần", "lên", 
    "lúc", "lúc_này", "lúc_trước", "mang", "mọi", "mỗi", "một", "nay", "này", "nào", "nào_đó", "nếu", "nhiều", "những", 
    "nơi", "nước", "phải", "phần", "qua", "rất", "rằng", "rồi", "sau", "sau_đó", "siêu", "so_với", "song", "sẽ", "sự", 
    "theo", "thành", "thay", "thì", "thế", "thế_là", "thế_nào", "thế_thì", "thời_gian", "tôi", "tao", "tại", "tại_sao", 
    "tất_cả", "từng", "từ", "từ_khi", "từ_đó", "và", "vào", "vì", "vì_vậy", "vậy", "vậy_thì", "về", "với", "xa", "xem", 
    "xuống", "đang", "đã", "đây", "đến", "đều", "để", "đó", "được", "đến_khi", "đến_lúc", "ở", "ở_đây", "ở_đó"
}

# Units to remove
UNITS = {
    # Length
    "km", "m", "dm", "cm", "mm", "nm", "micromet", "inch", "foot", "yard",
    'kilomet', 'mets', 'xentimet', 'xentimmét', 'xăngtimet', 'milimet', 'milimét', 'centimet', 'mili',
    # Area
    'km2', 'm2', 'dm2', 'cm2', 'mm2', 'ha', 'mét vuông', 'met vuong', 'héc-ta', 'hécta', 'hecta',
    # Weight
    "tấn", "tạ", "yến", 'kg', 'g', 'mg', 'gam', 'kilogam', 'miligam', 'cân', 'lạng', 'chỉ',
    # Volume
    "m3", "dm3", "cm3", "ml", "l", "lit", "lít", 'mét khối', 'mililit',
    # Time
    "giây", "phút", "giờ", "ngày", "tuần", "tháng", "năm",
    # Data
    "bit", "byte", 'mb', 'gb', 'tb', 'kb', 'kilobyte', 'megabyte', 'gigabyte', 'terabyte',
    # Power
    "w", "kw", "mw", "gw", 'watt', 'kilowatt', 'megawatt', 'gigawatt', 'oát', 'v', 'a', 'ampe', 'vôn', 'jun',
    # Currency
    "vnđ", "đ", "usd", "eur", "aud", "cad", "gbp", "jpy", "cny", 'đô_la', 'bảng_anh', 'yên_nhật', 'nhân_dân_tệ',
    "k", "nghìn", "ngàn", "triệu", "tỷ", "củ", "cành",
}

# URLs for external services
SPELLING_CORRECTION_URL = "https://ailab.siu.edu.vn/product/spelling/"
PHOBERT_MODEL_NAME = "vinai/phobert-base"

# Batch processing
BATCH_SIZE = 32
MAX_CHARS_PER_BATCH = 1600
BATCH_SEP = "<_SEP_>"

# Class weights for imbalanced data
USE_CLASS_WEIGHTS = True

# Feature extraction methods
FEATURE_METHODS = ['bow', 'tfidf', 'phobert']
DEFAULT_FEATURE_METHOD = 'tfidf'

# Model types
MODEL_TYPES = ['nb', 'svm']
DEFAULT_MODEL_TYPE = 'svm'

# Output formats
OUTPUT_FORMATS = ['pdf', 'png']
DEFAULT_OUTPUT_FORMAT = 'pdf'

# Visualization settings
PLOT_DPI = 100
PLOT_FIGURE_SIZE = (10, 8)
CONFUSION_MATRIX_CMAP = 'Blues'

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Ensure directories exist
def ensure_directories():
    """Create necessary directories if they don't exist"""
    for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, DICT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ensure_directories()
    print("✓ Project directories ready")
