"""
Inference script for Vietnamese Sentiment Classification
Make predictions on new data using trained models
"""
import logging
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from src.config import (
    MODELS_DIR, DEFAULT_FEATURE_METHOD, DEFAULT_MODEL_TYPE,
    CLASS_LABELS, LABEL_REVERSE_MAPPING, OUTPUTS_DIR
)
from src.preprocessor import TextPreprocessor, load_dictionary
from src.feature_extractor import FeatureExtractor
from src.model_trainer import ModelTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentPredictor:
    """Make predictions on new texts"""
    
    def __init__(self, feature_method=DEFAULT_FEATURE_METHOD,
                 model_name=DEFAULT_MODEL_TYPE, use_dictionary=False):
        """
        Initialize predictor
        
        Args:
            feature_method: 'bow', 'tfidf', or 'phobert'
            model_name: Model name ('nb' or 'svm')
            use_dictionary: Use Vietnamese dictionary
        """
        self.feature_method = feature_method
        self.model_name = model_name
        self.use_dictionary = use_dictionary
        
        # Initialize components
        self.preprocessor = TextPreprocessor(use_spelling_correction=False)
        self.extractor = FeatureExtractor()
        self.trainer = ModelTrainer()
        self.dictionary = None
        self.model = None
        
        # Load dictionary if needed
        if use_dictionary:
            try:
                from src.config import DICTIONARY_PATH
                self.dictionary = load_dictionary(str(DICTIONARY_PATH))
            except Exception as e:
                logger.warning(f"Could not load dictionary: {e}")
        
        # Load model and vectorizer
        self._load_model()
    
    def _load_model(self):
        """Load trained model and vectorizer"""
        logger.info(f"Loading {self.feature_method}_{self.model_name} model...")
        
        # Load vectorizer
        try:
            if self.feature_method == 'bow':
                self.extractor.load_bow_vectorizer()
            elif self.feature_method == 'tfidf':
                self.extractor.load_tfidf_vectorizer()
            elif self.feature_method == 'phobert':
                self.extractor.fit_phobert()
        except Exception as e:
            logger.error(f"Failed to load vectorizer: {e}")
            raise
        
        # Load model
        try:
            full_model_name = f'{self.feature_method}_{self.model_name}'
            self.model = self.trainer.load_model(full_model_name)
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        logger.info("✓ Model loaded successfully")
    
    def preprocess_text(self, text: str) -> str:
        \"\"\"Preprocess single text\"\"\"\n        # Normalize\n        text = self.preprocessor.normalize_text(text)\n        \n        # Tokenize\n        tokens = self.preprocessor.tokenize_text(text)\n        \n        # Filter by dictionary\n        if self.dictionary:\n            tokens = self.preprocessor.filter_by_dictionary(tokens, self.dictionary)\n        \n        # Join tokens\n        processed = ' '.join([' '.join(segment) for segment in tokens if segment])\n        \n        # Remove stopwords\n        processed = self.preprocessor.remove_stopwords(processed)\n        \n        return processed\n    \n    def predict(self, texts, return_probabilities=False):\n        \"\"\"\n        Make predictions on texts\n        \n        Args:\n            texts: Single text (str) or list of texts\n            return_probabilities: Whether to return prediction probabilities\n            \n        Returns:\n            Predictions (labels or probabilities)\n        \"\"\"\n        # Convert single text to list\n        if isinstance(texts, str):\n            texts = [texts]\n            single_input = True\n        else:\n            single_input = False\n        \n        logger.info(f\"Processing {len(texts)} text(s)...\")\n        \n        # Preprocess\n        processed_texts = [self.preprocess_text(text) for text in texts]\n        \n        # Extract features\n        X = self.extractor.extract_features(processed_texts, method=self.feature_method, fit=False)\n        \n        # Predict\n        predictions = self.trainer.predict(self.model, X, use_scaler=True)\n        \n        # Convert to labels\n        pred_labels = [LABEL_REVERSE_MAPPING.get(pred, str(pred)) for pred in predictions]\n        \n        # Get probabilities if requested\n        if return_probabilities:\n            try:\n                proba = self.trainer.predict_proba(self.model, X, use_scaler=True)\n                if isinstance(proba, np.ndarray):\n                    # For SVM decision function, we need to convert\n                    if proba.ndim == 2 and proba.shape[1] == 3:\n                        # Normalize to probabilities\n                        proba = (proba - proba.min(axis=1, keepdims=True)) / (proba.max(axis=1, keepdims=True) - proba.min(axis=1, keepdims=True) + 1e-8)\n                    proba_dict = {CLASS_LABELS[i]: proba[j, i] if i < proba.shape[1] else 0 \n                                 for j in range(len(proba)) for i in range(3)}\n                else:\n                    proba_dict = None\n            except:\n                proba_dict = None\n        else:\n            proba_dict = None\n        \n        # Return in same format as input\n        if single_input:\n            return pred_labels[0], proba_dict\n        else:\n            return pred_labels, proba_dict\n    \n    def predict_batch_file(self, input_file: str, output_file: str = None,\n                          text_column: str = 'text'):\n        \"\"\"\n        Predict on batch of texts from CSV file\n        \n        Args:\n            input_file: Path to input CSV file\n            output_file: Path to save predictions (optional)\n            text_column: Name of column with texts\n            \n        Returns:\n            DataFrame with predictions\n        \"\"\"\n        # Read input\n        logger.info(f\"Reading {input_file}...\")\n        df = pd.read_csv(input_file, encoding='utf-8')\n        \n        if text_column not in df.columns:\n            raise ValueError(f\"Column '{text_column}' not found in CSV\")\n        \n        # Predict\n        logger.info(f\"Making predictions on {len(df)} texts...\")\n        texts = df[text_column].tolist()\n        predictions, _ = self.predict(texts)\n        \n        # Add to dataframe\n        df['predicted_sentiment'] = predictions\n        \n        # Save if requested\n        if output_file:\n            df.to_csv(output_file, index=False, encoding='utf-8')\n            logger.info(f\"✓ Results saved to {output_file}\")\n        \n        return df\n\n\ndef main():\n    \"\"\"Command line interface for predictions\"\"\"\n    parser = argparse.ArgumentParser(description='Vietnamese Sentiment Classification - Predict')\n    \n    parser.add_argument('text', nargs='?', help='Text to predict')\n    parser.add_argument('--input-file', type=str, help='Input CSV file')\n    parser.add_argument('--output-file', type=str, help='Output CSV file')\n    parser.add_argument('--text-column', type=str, default='text', help='Column name with texts')\n    parser.add_argument('--feature-method', type=str, default=DEFAULT_FEATURE_METHOD,\n                       choices=['bow', 'tfidf', 'phobert'])\n    parser.add_argument('--model-type', type=str, default=DEFAULT_MODEL_TYPE,\n                       choices=['nb', 'svm'])\n    parser.add_argument('--use-dictionary', action='store_true', default=False)\n    parser.add_argument('--probabilities', action='store_true', default=False,\n                       help='Show prediction probabilities')\n    \n    args = parser.parse_args()\n    \n    # Initialize predictor\n    try:\n        predictor = SentimentPredictor(\n            feature_method=args.feature_method,\n            model_name=args.model_type,\n            use_dictionary=args.use_dictionary\n        )\n    except Exception as e:\n        logger.error(f\"Failed to initialize predictor: {e}\")\n        return 1\n    \n    try:\n        # Batch prediction from file\n        if args.input_file:\n            output_file = args.output_file or f\"predictions_{Path(args.input_file).stem}.csv\"\n            df_results = predictor.predict_batch_file(\n                args.input_file,\n                output_file=output_file,\n                text_column=args.text_column\n            )\n            logger.info(f\"\\nFirst 5 predictions:\")\n            logger.info(df_results[['text', 'predicted_sentiment']].head())\n        \n        # Single prediction\n        elif args.text:\n            pred, proba = predictor.predict(args.text, return_probabilities=args.probabilities)\n            logger.info(f\"\\nText: {args.text}\")\n            logger.info(f\"Prediction: {pred}\")\n            if proba:\n                logger.info(\"Probabilities:\")\n                for label, prob in sorted(proba.items(), key=lambda x: x[1], reverse=True):\n                    logger.info(f\"  {label}: {prob:.4f}\")\n        \n        # Interactive mode\n        else:\n            logger.info(\"\\nInteractive Prediction Mode (type 'quit' to exit)\")\n            logger.info(\"=\"*50)\n            while True:\n                text = input(\"\\nEnter text: \").strip()\n                if text.lower() == 'quit':\n                    break\n                if not text:\n                    continue\n                \n                pred, proba = predictor.predict(text, return_probabilities=args.probabilities)\n                print(f\"Prediction: {pred}\")\n                if proba:\n                    print(\"Probabilities:\")\n                    for label, prob in sorted(proba.items(), key=lambda x: x[1], reverse=True):\n                        print(f\"  {label}: {prob:.4f}\")\n    \n    except Exception as e:\n        logger.error(f\"Prediction failed: {e}\", exc_info=True)\n        return 1\n    \n    return 0\n\n\nif __name__ == \"__main__\":\n    exit(main())\n