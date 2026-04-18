"""
Text preprocessing module for Vietnamese Sentiment Classification
Handles text cleaning, normalization, tokenization, and stopword removal
"""
import re
import logging
import time
import json
import requests
from typing import List, Set, Optional
from bs4 import BeautifulSoup as bs4
from tqdm import tqdm
from src.config import STOPWORDS, UNITS, SPELLING_CORRECTION_URL, BATCH_SEP, MAX_CHARS_PER_BATCH

logger = logging.getLogger(__name__)

# Global VnCoreNLP instance (initialized on demand)
_rdr = None


def get_vncorenlp():
    """Get or initialize VnCoreNLP instance"""
    global _rdr
    if _rdr is None:
        try:
            import py_vncorenlp
            logger.info("Initializing VnCoreNLP...")
            py_vncorenlp.download_model(save_dir='./')
            _rdr = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir='./')
            logger.info("✓ VnCoreNLP initialized")
        except Exception as e:
            logger.error(f"Failed to initialize VnCoreNLP: {e}")
            raise
    return _rdr


class TextPreprocessor:
    """Handles text preprocessing for Vietnamese text"""
    
    def __init__(self, use_spelling_correction: bool = False):
        """
        Initialize TextPreprocessor
        
        Args:
            use_spelling_correction: Whether to use online spelling correction service
        """
        self.use_spelling_correction = use_spelling_correction
        self.rdr = get_vncorenlp()
    
    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Basic text normalization: remove HTML, URLs, special chars, digits
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        # Remove HTML tags
        text = bs4(text, "html.parser").get_text()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
        
        # Remove special characters except punctuation
        text = re.sub(r'[^\w\s,.!?]', '', text)
        
        # Remove digits
        text = re.sub(r'\d+', '', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def correct_spelling_batch(self, batch_text: str, retries: int = 3, delay: int = 2) -> str:
        """
        Correct spelling for a batch of text using external service
        
        Args:
            batch_text: Text batch to correct
            retries: Number of retry attempts
            delay: Delay between retries in seconds
            
        Returns:
            Corrected text
        """
        for attempt in range(retries):
            try:
                response = requests.post(SPELLING_CORRECTION_URL, data={"input": batch_text})
                soup = bs4(response.text, 'html.parser')
                result = soup.find("span", string=lambda s: s and "Result" in str(s))
                
                if not result:
                    raise RuntimeError("No result found in response")
                
                p = result.find_next("p")
                corrected_text = p.get_text(separator=" ", strip=True)
                return corrected_text
                
            except Exception as e:
                if attempt < retries - 1:
                    logger.warning(f"Retry {attempt + 1}/{retries} after error: {e}")
                    time.sleep(delay)
                else:
                    logger.error(f"Failed to correct spelling after {retries} retries: {e}")
                    raise
    
    @staticmethod
    def find_max_lines_for_batch(texts: List[str], start_idx: int, 
                                max_chars: int = MAX_CHARS_PER_BATCH, 
                                sep: str = BATCH_SEP) -> int:
        """Find maximum number of texts that fit in character limit"""
        n = len(texts)
        low, high = 1, n - start_idx
        best = 1
        
        while low <= high:
            mid = (low + high) // 2
            candidate = sep + " " + f" {sep} ".join(texts[start_idx:start_idx+mid]) + f" {sep}"
            
            if len(candidate) <= max_chars:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        
        return best
    
    @staticmethod
    def create_batches(texts: List[str], max_chars: int = MAX_CHARS_PER_BATCH, 
                      sep: str = BATCH_SEP) -> List[str]:
        """Create batches of texts respecting character limit"""
        batches = []
        i = 0
        n = len(texts)
        
        while i < n:
            max_lines = TextPreprocessor.find_max_lines_for_batch(texts, i, max_chars, sep)
            batch = f" {sep} ".join(texts[i:i+max_lines])
            batches.append(batch)
            i += max_lines
        
        return batches
    
    def correct_spelling(self, texts: List[str]) -> List[str]:
        """
        Correct spelling for list of texts
        
        Args:
            texts: List of texts to correct
            
        Returns:
            List of corrected texts
        """
        if not self.use_spelling_correction:
            logger.info("Spelling correction disabled, returning original texts")
            return texts
        
        logger.info(f"Correcting spelling for {len(texts)} texts...")
        batches = self.create_batches(texts)
        all_corrected = []
        
        for batch in tqdm(batches, desc="Correcting spelling"):
            try:
                corrected_batch = self.correct_spelling_batch(batch)
                parts = re.split(rf"\s*{re.escape(BATCH_SEP)}\s*", corrected_batch)
                parts = [p.strip() for p in parts if p.strip()]
                all_corrected.extend(parts)
                time.sleep(2)  # Rate limiting
            except Exception as e:
                logger.error(f"Error in batch correction: {e}, skipping batch")
                continue
        
        logger.info(f"✓ Corrected {len(all_corrected)} texts")
        return all_corrected
    
    def tokenize_text(self, text: str) -> List[List[str]]:
        """
        Tokenize text using VnCoreNLP word segmentation
        
        Args:
            text: Input text
            
        Returns:
            List of token lists (one per sentence)
        """
        try:
            segments = self.rdr.word_segment(text)
            result = []
            
            for segment in segments:
                tokens = segment.split()
                cleaned_tokens = [token.strip().lower() for token in tokens if token.strip()]
                
                # Remove punctuation and special characters
                cleaned_tokens = [re.sub(r'[^\w\s]', '', token) for token in cleaned_tokens 
                                if re.sub(r'[^\w\s]', '', token)]
                
                # Remove leading underscores
                cleaned_tokens = [re.sub(r'^_+', '', token) for token in cleaned_tokens 
                                if re.sub(r'^_+', '', token)]
                
                # Remove control characters
                cleaned_tokens = [re.sub(r'[\x00-\x1F\x7F-\x9F\u200B-\u200D\u2060\uFEFF]', '', token) 
                                for token in cleaned_tokens 
                                if re.sub(r'[\x00-\x1F\x7F-\x9F\u200B-\u200D\u2060\uFEFF]', '', token)]
                
                # Remove empty tokens and keep only those with length > 1
                cleaned_tokens = [token for token in cleaned_tokens if len(token) > 1]
                
                if cleaned_tokens:
                    result.append(cleaned_tokens)
            
            return result
        except Exception as e:
            logger.error(f"Tokenization error: {e}")
            return []
    
    def filter_by_dictionary(self, tokens: List[List[str]], dictionary: Set[str]) -> List[List[str]]:
        """
        Filter tokens to keep only those in dictionary
        
        Args:
            tokens: List of token lists
            dictionary: Set of valid words
            
        Returns:
            Filtered token lists
        """
        filtered = []
        
        for segment in tokens:
            clean_segment = [word for word in segment 
                           if re.sub(r'[^\w\s+]', '', word).lower() in dictionary and len(word) > 1]
            if clean_segment:
                filtered.append(clean_segment)
        
        return filtered if filtered else []
    
    @staticmethod
    def remove_stopwords(text: str, stopwords: Set[str] = None, units: Set[str] = None) -> str:
        """
        Remove stopwords and units from text
        
        Args:
            text: Input text
            stopwords: Set of stopwords to remove
            units: Set of units to remove
            
        Returns:
            Text without stopwords
        """
        if stopwords is None:
            stopwords = STOPWORDS
        if units is None:
            units = UNITS
        
        words = text.split()
        filtered = [word for word in words if word not in stopwords and word not in units]
        return ' '.join(filtered)
    
    def process_batch(self, texts: List[str], remove_stopwords: bool = True, 
                     dictionary: Optional[Set[str]] = None) -> List[str]:
        """
        Complete preprocessing pipeline for batch of texts
        
        Args:
            texts: List of texts to preprocess
            remove_stopwords: Whether to remove stopwords
            dictionary: Dictionary for filtering (if None, no filtering)
            
        Returns:
            List of preprocessed texts
        """
        logger.info(f"Processing {len(texts)} texts...")
        
        processed_texts = []
        
        for text in tqdm(texts, desc="Normalizing"):
            # Normalize
            text = self.normalize_text(text)
            
            # Tokenize
            tokens = self.tokenize_text(text)
            
            # Filter by dictionary if provided
            if dictionary:
                tokens = self.filter_by_dictionary(tokens, dictionary)
            
            if not any(tokens):
                continue
            
            # Join tokens
            joined = ' '.join([' '.join(segment) for segment in tokens if segment])
            
            # Remove stopwords
            if remove_stopwords:
                joined = self.remove_stopwords(joined)
            
            if joined.strip():
                processed_texts.append(joined)
        
        logger.info(f"✓ Processed {len(processed_texts)} texts")
        return processed_texts


def load_dictionary(dict_path: str) -> Set[str]:
    """
    Load Vietnamese dictionary from file
    
    Args:
        dict_path: Path to dictionary file
        
    Returns:
        Set of words in dictionary
    """
    try:
        with open(dict_path, 'r', encoding='utf-8') as f:
            words = [json.loads(line)['text'].lower() for line in f.readlines()]
            dictionary = {('_'.join(word.split()) if len(word.split()) > 1 else word) for word in words}
        
        logger.info(f"✓ Loaded {len(dictionary)} words from dictionary")
        return dictionary
    except Exception as e:
        logger.error(f"Failed to load dictionary: {e}")
        return set()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test preprocessor
    preprocessor = TextPreprocessor(use_spelling_correction=False)
    
    # Test text
    test_text = "Sản phẩm rất tốt, giao hàng nhanh! 😊"
    print(f"\nOriginal: {test_text}")
    
    # Normalize
    normalized = preprocessor.normalize_text(test_text)
    print(f"Normalized: {normalized}")
    
    # Tokenize
    tokens = preprocessor.tokenize_text(normalized)
    print(f"Tokenized: {tokens}")
