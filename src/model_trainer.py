"""
Model training module for Vietnamese Sentiment Classification
Handles training of various classification models
"""
import pickle
import logging
from typing import Union, Optional, Tuple
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from src.config import (
    TEST_SIZE, RANDOM_STATE, LABEL_MAPPING, CLASS_LABELS,
    BOW_NB_MODEL, BOW_SVM_MODEL, TFIDF_NB_MODEL, TFIDF_SVM_MODEL
)

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and manage classification models"""
    
    def __init__(self, random_state: int = RANDOM_STATE):
        """
        Initialize ModelTrainer
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
    
    # ==================== Naive Bayes ====================
    
    def train_naive_bayes(self, X_train, y_train, handle_imbalance: bool = False) -> MultinomialNB:
        """
        Train Multinomial Naive Bayes classifier
        
        Args:
            X_train: Training features (sparse matrix preferred)
            y_train: Training labels
            handle_imbalance: Whether to handle class imbalance
            
        Returns:
            Trained model
        """
        logger.info("Training Naive Bayes...")
        
        if handle_imbalance:
            X_train, y_train = self._handle_imbalance(X_train, y_train)
        
        model = MultinomialNB(alpha=1.0)
        model.fit(X_train, y_train)
        
        logger.info("✓ Naive Bayes training complete")
        return model
    
    # ==================== Support Vector Machine ====================
    
    def train_svm(self, X_train, y_train, handle_imbalance: bool = False, 
                  kernel: str = 'linear', C: float = 1.0) -> SVC:
        """
        Train Support Vector Machine classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
            handle_imbalance: Whether to handle class imbalance
            kernel: Kernel type ('linear', 'rbf', 'poly')
            C: Regularization parameter
            
        Returns:
            Trained model
        """
        logger.info(f"Training SVM (kernel={kernel}, C={C})...")
        
        if handle_imbalance:
            X_train, y_train = self._handle_imbalance(X_train, y_train)
        
        # Scale features for SVM
        scaler = StandardScaler(with_mean=False)
        X_train_scaled = scaler.fit_transform(X_train)
        self.scalers['svm'] = scaler
        
        # Calculate class weights
        class_weight = self._calculate_class_weights(y_train)
        
        model = SVC(
            kernel=kernel,
            C=C,
            gamma='scale',
            random_state=self.random_state,
            class_weight=class_weight,
            max_iter=1000
        )
        model.fit(X_train_scaled, y_train)
        
        logger.info("✓ SVM training complete")
        return model
    
    # ==================== Hyperparameter Tuning ====================
    
    def tune_svm(self, X_train, y_train, cv: int = 5) -> Tuple[dict, float]:
        """
        Tune SVM hyperparameters using GridSearchCV
        
        Args:
            X_train: Training features
            y_train: Training labels
            cv: Number of cross-validation folds
            
        Returns:
            Tuple of (best_params, best_score)
        """
        logger.info("Tuning SVM hyperparameters...")
        
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }
        
        # Scale features
        scaler = StandardScaler(with_mean=False)
        X_scaled = scaler.fit_transform(X_train)
        self.scalers['svm'] = scaler
        
        # Calculate class weights
        class_weight = self._calculate_class_weights(y_train)
        
        svm = SVC(random_state=self.random_state, class_weight=class_weight)
        
        grid_search = GridSearchCV(
            svm, param_grid, cv=cv, scoring='f1_weighted',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_scaled, y_train)
        
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_
        
        logger.info(f"✓ Best params: {best_params}, Score: {best_score:.4f}")
        
        return best_params, best_score
    
    # ==================== Helper Methods ====================
    
    @staticmethod
    def _handle_imbalance(X_train, y_train):
        """
        Handle class imbalance using SMOTE + undersampling
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Balanced (X_train, y_train)
        """
        logger.info("Handling class imbalance with SMOTE + undersampling...")
        
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('undersample', RandomUnderSampler(random_state=42))
        ])
        
        X_balanced, y_balanced = pipeline.fit_resample(X_train, y_train)
        
        logger.info(f"Balanced samples: {np.bincount(y_balanced)}")
        
        return X_balanced, y_balanced
    
    @staticmethod
    def _calculate_class_weights(y_train) -> dict:
        """Calculate balanced class weights"""
        n_samples = len(y_train)
        n_classes = len(np.unique(y_train))
        
        weights = {}
        for class_id in np.unique(y_train):
            class_count = np.sum(y_train == class_id)
            weights[class_id] = n_samples / (n_classes * class_count)
        
        logger.debug(f"Class weights: {weights}")
        return weights
    
    # ==================== Evaluation ====================
    
    def evaluate(self, model, X_test, y_test, target_names: list = None) -> dict:
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            target_names: Names of classes
            
        Returns:
            Dictionary with evaluation metrics
        """
        if target_names is None:
            target_names = CLASS_LABELS
        
        logger.info("Evaluating model...")
        
        # Scale if needed
        if 'svm' in self.scalers:
            X_test = self.scalers['svm'].transform(X_test)
        
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        metrics = {
            'classification_report': report,
            'f1_score': f1,
            'y_pred': y_pred,
            'y_test': y_test
        }
        
        logger.info(f"✓ F1-Score (weighted): {f1:.4f}")
        
        return metrics
    
    # ==================== Train-Test Split ====================
    
    @staticmethod
    def split_data(X, y, test_size: float = TEST_SIZE, 
                  random_state: int = RANDOM_STATE) -> Tuple[any, any, any, any]:
        """
        Split data into train and test sets
        
        Args:
            X: Features
            y: Labels
            test_size: Fraction of data for testing
            random_state: Random seed
            
        Returns:
            (X_train, X_test, y_train, y_test)
        """
        logger.info(f"Splitting data: train={1-test_size}, test={test_size}...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    # ==================== Save/Load ====================
    
    def save_model(self, model, name: str, path: Optional[str] = None) -> str:
        """
        Save trained model to file
        
        Args:
            model: Model to save
            name: Model name/identifier
            path: Custom path (optional)
            
        Returns:
            Path where model was saved
        """
        # Use default path based on name if not provided
        if path is None:
            if name == 'bow_nb':
                path = str(BOW_NB_MODEL)
            elif name == 'bow_svm':
                path = str(BOW_SVM_MODEL)
            elif name == 'tfidf_nb':
                path = str(TFIDF_NB_MODEL)
            elif name == 'tfidf_svm':
                path = str(TFIDF_SVM_MODEL)
            else:
                path = f"models/{name}.pkl"
        
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        
        logger.info(f"✓ Model '{name}' saved to {path}")
        self.models[name] = model
        
        return path
    
    def load_model(self, name: str, path: Optional[str] = None):
        """
        Load trained model from file
        
        Args:
            name: Model name/identifier
            path: Custom path (optional)
            
        Returns:
            Loaded model
        """
        if path is None:
            if name == 'bow_nb':
                path = str(BOW_NB_MODEL)
            elif name == 'bow_svm':
                path = str(BOW_SVM_MODEL)
            elif name == 'tfidf_nb':
                path = str(TFIDF_NB_MODEL)
            elif name == 'tfidf_svm':
                path = str(TFIDF_SVM_MODEL)
            else:
                path = f"models/{name}.pkl"
        
        with open(path, 'rb') as f:
            model = pickle.load(f)
        
        logger.info(f"✓ Model '{name}' loaded from {path}")
        self.models[name] = model
        
        return model
    
    def predict(self, model, X, use_scaler: bool = True):
        """
        Make predictions
        
        Args:
            model: Trained model
            X: Features to predict on
            use_scaler: Whether to apply scaler
            
        Returns:
            Predictions
        """
        if use_scaler and 'svm' in self.scalers:
            X = self.scalers['svm'].transform(X)
        
        return model.predict(X)
    
    def predict_proba(self, model, X, use_scaler: bool = True):
        """
        Get prediction probabilities
        
        Args:
            model: Trained model
            X: Features
            use_scaler: Whether to apply scaler
            
        Returns:
            Probability predictions
        """
        if use_scaler and 'svm' in self.scalers:
            X = self.scalers['svm'].transform(X)
        
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(X)
        elif hasattr(model, 'decision_function'):
            # For SVM
            return model.decision_function(X)
        else:
            raise ValueError("Model does not support probability predictions")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example usage
    from sklearn.datasets import make_classification
    
    # Generate dummy data
    X, y = make_classification(n_samples=300, n_features=100, n_classes=3,
                              n_informative=50, random_state=42)
    
    trainer = ModelTrainer()
    
    # Split data
    X_train, X_test, y_train, y_test = trainer.split_data(X, y)
    
    # Train Naive Bayes
    nb_model = trainer.train_naive_bayes(X_train, y_train)
    metrics = trainer.evaluate(nb_model, X_test, y_test)
    print(f"\nNaive Bayes F1-Score: {metrics['f1_score']:.4f}")
    
    # Train SVM
    print("\n" + "="*50)
    svm_model = trainer.train_svm(X_train, y_train, kernel='rbf')
    metrics = trainer.evaluate(svm_model, X_test, y_test)
    print(f"SVM F1-Score: {metrics['f1_score']:.4f}")
