"""
Feature extraction module for Vietnamese Sentiment Classification
Supports BoW, TF-IDF, and PhoBERT embeddings
"""
import pickle
import logging
from typing import List, Tuple, Union
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from tqdm import tqdm
from src.config import (
    BOW_VECTORIZER, TFIDF_VECTORIZER, DEFAULT_FEATURE_METHOD,
    PHOBERT_TOKENIZER, PHOBERT_MODEL
)

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract features from text data"""
    
    def __init__(self):
        """Initialize FeatureExtractor"""
        self.bow_vectorizer = None
        self.tfidf_vectorizer = None
        self.phobert_tokenizer = None
        self.phobert_model = None
    
    # ==================== Bag of Words ====================
    
    def fit_bow_vectorizer(self, texts: List[str], max_features: int = None) -> None:
        """
        Fit CountVectorizer for Bag of Words
        
        Args:
            texts: List of texts to fit on
            max_features: Maximum number of features (None = no limit)
        """
        logger.info("Fitting BoW vectorizer...")
        self.bow_vectorizer = CountVectorizer(
            max_features=max_features,
            lowercase=True,
            token_pattern=r'\b\w+\b',
            min_df=2,
            max_df=0.95
        )
        self.bow_vectorizer.fit(texts)
        logger.info(f"✓ BoW vectorizer fitted with {len(self.bow_vectorizer.get_feature_names_out())} features")
    
    def transform_bow(self, texts: List[str]) -> csr_matrix:
        """
        Transform texts to BoW vectors
        
        Args:
            texts: List of texts to transform
            
        Returns:
            Sparse matrix of BoW vectors
        """
        if self.bow_vectorizer is None:
            raise ValueError("BoW vectorizer not fitted. Call fit_bow_vectorizer first.")
        
        logger.info(f"Transforming {len(texts)} texts to BoW...")
        X = self.bow_vectorizer.transform(texts)
        logger.info(f"✓ Shape: {X.shape}")
        return X
    
    def fit_transform_bow(self, texts: List[str], max_features: int = None) -> csr_matrix:
        """Fit and transform texts in one step"""
        self.fit_bow_vectorizer(texts, max_features)
        return self.transform_bow(texts)
    
    def save_bow_vectorizer(self, path: str = None) -> None:
        """Save BoW vectorizer to file"""
        path = path or str(BOW_VECTORIZER)
        with open(path, 'wb') as f:
            pickle.dump(self.bow_vectorizer, f)
        logger.info(f"✓ BoW vectorizer saved to {path}")
    
    def load_bow_vectorizer(self, path: str = None) -> None:
        """Load BoW vectorizer from file"""
        path = path or str(BOW_VECTORIZER)
        with open(path, 'rb') as f:
            self.bow_vectorizer = pickle.load(f)
        logger.info(f"✓ BoW vectorizer loaded from {path}")
    
    # ==================== TF-IDF ====================
    
    def fit_tfidf_vectorizer(self, texts: List[str], max_features: int = None) -> None:
        """
        Fit TfidfVectorizer
        
        Args:
            texts: List of texts to fit on
            max_features: Maximum number of features
        """
        logger.info("Fitting TF-IDF vectorizer...")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            lowercase=True,
            token_pattern=r'\b\w+\b',
            min_df=2,
            max_df=0.95,
            norm='l2',
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True
        )
        self.tfidf_vectorizer.fit(texts)
        logger.info(f"✓ TF-IDF vectorizer fitted with {len(self.tfidf_vectorizer.get_feature_names_out())} features")
    
    def transform_tfidf(self, texts: List[str]) -> csr_matrix:
        """
        Transform texts to TF-IDF vectors
        
        Args:
            texts: List of texts to transform
            
        Returns:
            Sparse matrix of TF-IDF vectors
        """
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted. Call fit_tfidf_vectorizer first.")
        
        logger.info(f"Transforming {len(texts)} texts to TF-IDF...")
        X = self.tfidf_vectorizer.transform(texts)
        logger.info(f"✓ Shape: {X.shape}")
        return X
    
    def fit_transform_tfidf(self, texts: List[str], max_features: int = None) -> csr_matrix:
        """Fit and transform texts in one step"""
        self.fit_tfidf_vectorizer(texts, max_features)
        return self.transform_tfidf(texts)
    
    def save_tfidf_vectorizer(self, path: str = None) -> None:
        """Save TF-IDF vectorizer to file"""
        path = path or str(TFIDF_VECTORIZER)
        with open(path, 'wb') as f:
            pickle.dump(self.tfidf_vectorizer, f)
        logger.info(f"✓ TF-IDF vectorizer saved to {path}")
    
    def load_tfidf_vectorizer(self, path: str = None) -> None:
        """Load TF-IDF vectorizer from file"""
        path = path or str(TFIDF_VECTORIZER)
        with open(path, 'rb') as f:
            self.tfidf_vectorizer = pickle.load(f)
        logger.info(f"✓ TF-IDF vectorizer loaded from {path}")
    
    # ==================== PhoBERT Embeddings ====================
    
    def fit_phobert(self, model_name: str = "vinai/phobert-base") -> None:
        """
        Load PhoBERT tokenizer and model
        
        Args:
            model_name: Name of PhoBERT model to load
        """
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            
            logger.info(f"Loading PhoBERT model: {model_name}...")
            self.phobert_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.phobert_model = AutoModel.from_pretrained(model_name)
            
            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.phobert_model.to(self.device)
            
            logger.info(f"✓ PhoBERT loaded on {self.device}")
        except ImportError:
            logger.error("transformers library not installed. Install with: pip install transformers torch")
            raise
        except Exception as e:
            logger.error(f"Failed to load PhoBERT: {e}")
            raise
    
    def get_phobert_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Get PhoBERT embeddings for texts
        
        Args:
            texts: List of texts
            batch_size: Batch size for processing
            
        Returns:
            Array of embeddings (num_texts, embedding_dim)
        """
        if self.phobert_model is None:
            raise ValueError("PhoBERT model not loaded. Call fit_phobert first.")
        
        try:
            import torch
            
            logger.info(f"Generating PhoBERT embeddings for {len(texts)} texts...")
            embeddings = []
            
            # Process in batches
            for i in tqdm(range(0, len(texts), batch_size), desc="PhoBERT embeddings"):
                batch_texts = texts[i:i+batch_size]
                
                # Tokenize
                inputs = self.phobert_tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt"
                )
                
                # Move to device
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Get embeddings
                with torch.no_grad():
                    outputs = self.phobert_model(**inputs)
                    # Use [CLS] token embedding
                    batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
                embeddings.append(batch_embeddings)
            
            embeddings = np.vstack(embeddings)
            logger.info(f"✓ Generated embeddings shape: {embeddings.shape}")
            return embeddings
        
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def save_phobert_model(self, path: str = None) -> None:
        """Save PhoBERT model"""
        path = path or str(PHOBERT_MODEL)
        if self.phobert_model is None:
            logger.warning("PhoBERT model not loaded")
            return
        
        self.phobert_model.save_pretrained(path)
        self.phobert_tokenizer.save_pretrained(path)
        logger.info(f"✓ PhoBERT model saved to {path}")
    
    def load_phobert_model(self, path: str = None) -> None:
        """Load PhoBERT model"""
        path = path or str(PHOBERT_MODEL)
        self.fit_phobert()
        logger.info(f"✓ PhoBERT model loaded from {path}")
    
    # ==================== Generic Interface ====================
    
    def extract_features(self, texts: List[str], method: str = DEFAULT_FEATURE_METHOD,
                        max_features: int = None, fit: bool = True) -> Union[csr_matrix, np.ndarray]:
        """
        Extract features using specified method
        
        Args:
            texts: List of texts
            method: Feature extraction method ('bow', 'tfidf', 'phobert')
            max_features: Maximum features (for bow/tfidf)
            fit: Whether to fit the vectorizer (set to False to transform only)
            
        Returns:
            Feature matrix (sparse for bow/tfidf, dense for phobert)
        """
        method = method.lower()
        
        if method == 'bow':
            if fit:
                return self.fit_transform_bow(texts, max_features)
            else:
                return self.transform_bow(texts)
        
        elif method == 'tfidf':
            if fit:
                return self.fit_transform_tfidf(texts, max_features)
            else:
                return self.transform_tfidf(texts)
        
        elif method == 'phobert':
            if fit:
                self.fit_phobert()
            return self.get_phobert_embeddings(texts)
        
        else:
            raise ValueError(f"Unknown method: {method}. Choose from: bow, tfidf, phobert")
    
    def get_feature_names(self, method: str = DEFAULT_FEATURE_METHOD) -> List[str]:
        """
        Get feature names for vectorizer
        
        Args:
            method: Feature extraction method
            
        Returns:
            List of feature names
        """
        if method == 'bow':
            if self.bow_vectorizer:
                return self.bow_vectorizer.get_feature_names_out().tolist()
        elif method == 'tfidf':
            if self.tfidf_vectorizer:
                return self.tfidf_vectorizer.get_feature_names_out().tolist()
        
        return []


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test feature extraction
    test_texts = [
        "sản phẩm tốt giao hàng nhanh",
        "chất lượng xấu dịch vụ tệ",
        "bình thường không tốt không xấu"
    ]
    
    extractor = FeatureExtractor()
    
    # Test BoW
    print("\n=== Bag of Words ===")
    X_bow = extractor.fit_transform_bow(test_texts)
    print(f"BoW shape: {X_bow.shape}")
    print(f"Features: {extractor.get_feature_names('bow')[:10]}")
    
    # Test TF-IDF
    print("\n=== TF-IDF ===")
    X_tfidf = extractor.fit_transform_tfidf(test_texts)
    print(f"TF-IDF shape: {X_tfidf.shape}")
    print(f"Features: {extractor.get_feature_names('tfidf')[:10]}")
