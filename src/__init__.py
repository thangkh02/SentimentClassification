"""
Vietnamese Sentiment Classification Package
A complete pipeline for training and predicting sentiment of Vietnamese texts
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "Vietnamese Sentiment Classification using ML and Deep Learning"

from src.config import ensure_directories
from src.data_loader import DataLoader
from src.preprocessor import TextPreprocessor, load_dictionary
from src.feature_extractor import FeatureExtractor
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator

# Initialize directories
ensure_directories()

__all__ = [
    'DataLoader',
    'TextPreprocessor',
    'load_dictionary',
    'FeatureExtractor',
    'ModelTrainer',
    'Evaluator',
]
