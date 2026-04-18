"""
Main training script for Vietnamese Sentiment Classification
Orchestrates the complete training pipeline
"""
import os
import logging
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Local imports
from src.config import (
    ensure_directories, LABEL_MAPPING, CLASS_LABELS, DEFAULT_FEATURE_METHOD,
    DEFAULT_MODEL_TYPE, OUTPUTS_DIR, MODELS_DIR
)
from src.data_loader import DataLoader
from src.preprocessor import TextPreprocessor, load_dictionary
from src.feature_extractor import FeatureExtractor
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(OUTPUTS_DIR / 'training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def setup_parser():
    """Setup command line argument parser"""
    parser = argparse.ArgumentParser(
        description='Train Vietnamese Sentiment Classification models'
    )
    
    parser.add_argument(
        '--data-dir', type=str, default=None,
        help='Path to data directory'
    )
    parser.add_argument(
        '--feature-method', type=str, default=DEFAULT_FEATURE_METHOD,
        choices=['bow', 'tfidf', 'phobert'],
        help='Feature extraction method'
    )
    parser.add_argument(
        '--model-type', type=str, default=DEFAULT_MODEL_TYPE,
        choices=['nb', 'svm'],
        help='Model type to train'
    )
    parser.add_argument(
        '--handle-imbalance', action='store_true', default=False,
        help='Handle class imbalance with SMOTE'
    )
    parser.add_argument(
        '--use-dictionary', action='store_true', default=False,
        help='Filter tokens using Vietnamese dictionary'
    )
    parser.add_argument(
        '--tune-hyperparams', action='store_true', default=False,
        help='Tune hyperparameters (slower)'
    )
    parser.add_argument(
        '--save-models', action='store_true', default=True,
        help='Save trained models'
    )
    parser.add_argument(
        '--output-dir', type=str, default=str(OUTPUTS_DIR),
        help='Output directory for results'
    )
    
    return parser


def load_and_prepare_data(data_dir=None, use_dictionary=False):
    """Load and preprocess data"""
    logger.info("="*60)
    logger.info("STEP 1: Loading and Preparing Data")
    logger.info("="*60)
    
    # Load data
    loader = DataLoader(data_dir)
    df, texts, labels = loader.prepare_data()
    
    if df.empty:
        logger.error("Failed to load data")
        return None, None, None
    
    logger.info(f"\nOriginal data:")
    logger.info(f"  Total samples: {len(df)}")
    print(f"  Label distribution:\n{labels.value_counts()}")
    
    # Preprocess texts
    logger.info("\n" + "="*60)
    logger.info("STEP 2: Text Preprocessing")
    logger.info("="*60)
    
    preprocessor = TextPreprocessor(use_spelling_correction=False)
    
    # Load dictionary if needed
    dictionary = None
    if use_dictionary:
        try:
            from src.config import DICTIONARY_PATH
            dictionary = load_dictionary(str(DICTIONARY_PATH))
        except Exception as e:
            logger.warning(f"Could not load dictionary: {e}")
    
    # Process texts
    processed_texts = preprocessor.process_batch(texts, remove_stopwords=True, dictionary=dictionary)
    
    if not processed_texts:
        logger.error("No texts after preprocessing")
        return None, None, None
    
    # Align labels with processed texts
    df_processed = df.copy()
    df_processed['processed_text'] = pd.Series(processed_texts)
    df_processed = df_processed[df_processed['processed_text'].notna()]
    
    labels_processed = df_processed['label']
    
    logger.info(f"\nAfter preprocessing:")
    logger.info(f"  Total samples: {len(processed_texts)}")
    print(f"  Label distribution:\n{labels_processed.value_counts()}")
    
    return processed_texts, labels_processed, df_processed


def extract_features(texts, method=DEFAULT_FEATURE_METHOD):
    """Extract features"""
    logger.info("\n" + "="*60)
    logger.info("STEP 3: Feature Extraction")
    logger.info("="*60)
    
    extractor = FeatureExtractor()
    
    logger.info(f"Using feature method: {method.upper()}")
    X = extractor.extract_features(texts, method=method, max_features=5000, fit=True)
    
    # Save vectorizers
    if method == 'bow':
        extractor.save_bow_vectorizer()
    elif method == 'tfidf':
        extractor.save_tfidf_vectorizer()
    
    logger.info(f"Feature matrix shape: {X.shape}")
    
    return X, extractor


def train_models(X, y, model_type=DEFAULT_MODEL_TYPE, handle_imbalance=False, tune_hyperparams=False):
    """Train models"""
    logger.info("\n" + "="*60)
    logger.info("STEP 4: Model Training")
    logger.info("="*60)
    
    trainer = ModelTrainer()
    
    # Split data
    X_train, X_test, y_train, y_test = trainer.split_data(X, y)
    
    models = {}
    results = {}
    
    # Train based on model type
    if model_type == 'nb' or model_type == 'all':
        logger.info("\nTraining Naive Bayes...")
        nb_model = trainer.train_naive_bayes(X_train, y_train, handle_imbalance=handle_imbalance)
        nb_metrics = trainer.evaluate(nb_model, X_test, y_test)
        
        models['naive_bayes'] = nb_model
        results['naive_bayes'] = nb_metrics
        
        logger.info(f"Naive Bayes F1-Score: {nb_metrics['f1_score']:.4f}")
    
    if model_type == 'svm' or model_type == 'all':
        logger.info("\nTraining SVM...")
        
        if tune_hyperparams:
            logger.info("Tuning hyperparameters...")
            best_params, best_score = trainer.tune_svm(X_train, y_train, cv=5)
            svm_model = trainer.train_svm(X_train, y_train, handle_imbalance=handle_imbalance,
                                         kernel=best_params['kernel'], C=best_params['C'])
        else:
            svm_model = trainer.train_svm(X_train, y_train, handle_imbalance=handle_imbalance)
        
        svm_metrics = trainer.evaluate(svm_model, X_test, y_test)
        
        models['svm'] = svm_model
        results['svm'] = svm_metrics
        
        logger.info(f"SVM F1-Score: {svm_metrics['f1_score']:.4f}")
    
    return trainer, models, results, (X_train, X_test, y_train, y_test)


def evaluate_and_visualize(trainer, models, results, data_split):
    """Evaluate models and create visualizations"""
    logger.info("\n" + "="*60)
    logger.info("STEP 5: Evaluation and Visualization")
    logger.info("="*60)
    
    X_train, X_test, y_train, y_test = data_split
    evaluator = Evaluator()
    
    for model_name, metrics in results.items():
        logger.info(f"\n--- {model_name.upper()} ---")
        
        report_text = metrics['classification_report']
        if isinstance(report_text, dict):
            # Print formatted report
            for key, value in report_text.items():
                if key in CLASS_LABELS or key in ['accuracy', 'macro avg', 'weighted avg']:
                    logger.info(f"{key}: {value}")
        else:
            logger.info(report_text)
        
        # Create visualizations
        try:
            y_pred = metrics['y_pred']
            y_true = metrics['y_test']
            
            evaluator.plot_confusion_matrix(y_true, y_pred, labels=CLASS_LABELS,
                                          title=f'{model_name.upper()} - Confusion Matrix',
                                          save_name=f'{model_name}_confusion_matrix')
            
            evaluator.plot_classification_report(y_true, y_pred, labels=CLASS_LABELS,
                                                save_name=f'{model_name}_classification_report')
        except Exception as e:
            logger.error(f"Error creating visualizations for {model_name}: {e}")
    
    # Model comparison
    if len(results) > 1:
        logger.info("\nCreating model comparison...")
        comparison_data = {name: {'f1_score': metrics['f1_score']} 
                          for name, metrics in results.items()}
        evaluator.plot_model_comparison(comparison_data, metric='f1_score',
                                       save_name='model_comparison')
    
    logger.info("✓ Visualizations saved to outputs/")


def save_results(trainer, models, results, feature_method, model_type):
    """Save models and results"""
    logger.info("\n" + "="*60)
    logger.info("STEP 6: Saving Models")
    logger.info("="*60)
    
    # Save models
    for model_name, model in models.items():
        full_name = f'{feature_method}_{model_name}'
        trainer.save_model(model, full_name)
    
    # Save results summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'feature_method': feature_method,
        'model_type': model_type,
        'models': {}
    }
    
    for model_name, metrics in results.items():
        summary['models'][model_name] = {
            'f1_score': float(metrics['f1_score']),
            'classification_report': metrics['classification_report']
        }
    
    logger.info(f"\nTraining Summary:")
    logger.info(f"  Feature Method: {feature_method}")
    logger.info(f"  Model Type: {model_type}")
    for model_name, model_results in summary['models'].items():
        logger.info(f"  {model_name}: F1={model_results['f1_score']:.4f}")


def main():
    """Main training pipeline"""
    parser = setup_parser()
    args = parser.parse_args()
    
    # Setup directories
    ensure_directories()
    
    logger.info("\n" + "="*60)
    logger.info("VIETNAMESE SENTIMENT CLASSIFICATION - TRAINING PIPELINE")
    logger.info("="*60)
    
    try:
        # Load and prepare data
        texts, labels, df_processed = load_and_prepare_data(
            data_dir=args.data_dir,
            use_dictionary=args.use_dictionary
        )
        
        if texts is None:
            logger.error("Data loading failed")
            return
        
        # Extract features
        X, extractor = extract_features(texts, method=args.feature_method)
        
        # Train models
        trainer, models, results, data_split = train_models(
            X, labels,
            model_type=args.model_type,
            handle_imbalance=args.handle_imbalance,
            tune_hyperparams=args.tune_hyperparams
        )
        
        # Evaluate and visualize
        evaluate_and_visualize(trainer, models, results, data_split)
        
        # Save
        if args.save_models:
            save_results(trainer, models, results, args.feature_method, args.model_type)
        
        logger.info("\n" + "="*60)
        logger.info("✓ TRAINING COMPLETED SUCCESSFULLY")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
