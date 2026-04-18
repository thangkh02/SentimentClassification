"""
Evaluation and visualization module for Vietnamese Sentiment Classification
Handles visualization of results, confusion matrices, and metrics
"""
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
from src.config import (
    OUTPUTS_DIR, DEFAULT_OUTPUT_FORMAT, PLOT_DPI, 
    PLOT_FIGURE_SIZE, CONFUSION_MATRIX_CMAP, CLASS_LABELS, LABEL_REVERSE_MAPPING
)

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = PLOT_FIGURE_SIZE
plt.rcParams['font.size'] = 10


class Evaluator:
    """Evaluate and visualize model performance"""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize Evaluator
        
        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = Path(output_dir) if output_dir else OUTPUTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_confusion_matrix(self, y_true, y_pred, labels: list = None,
                             title: str = "Confusion Matrix",
                             save_name: str = None) -> None:
        """
        Plot and save confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Label names
            title: Plot title
            save_name: Filename to save (without extension)
        """
        if labels is None:
            labels = CLASS_LABELS
        
        logger.info(f"Creating confusion matrix plot...")
        
        cm = confusion_matrix(y_true, y_pred)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap=CONFUSION_MATRIX_CMAP,
                   xticklabels=labels, yticklabels=labels, ax=ax, cbar=True)
        
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # Save
        if save_name:
            self._save_figure(fig, save_name)
        else:
            plt.show()
        
        plt.close()
    
    def plot_label_distribution(self, labels, title: str = "Label Distribution",
                               save_name: str = None) -> None:
        """
        Plot label distribution
        
        Args:
            labels: Series or array of labels
            title: Plot title
            save_name: Filename to save
        """
        logger.info(f"Creating label distribution plot...")
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Get value counts
        if hasattr(labels, 'value_counts'):
            value_counts = labels.value_counts()
        else:
            unique, counts = np.unique(labels, return_counts=True)
            value_counts = dict(zip(unique, counts))
        
        # Convert to label names if needed
        label_names = []
        for i in range(len(value_counts)):
            if i in LABEL_REVERSE_MAPPING:
                label_names.append(LABEL_REVERSE_MAPPING[i])
            else:
                label_names.append(str(i))
        
        # Plot
        sns.countplot(x=labels, ax=ax, palette='Set2')
        ax.set_xlabel('Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Set x-axis labels
        ax.set_xticklabels(label_names)
        
        # Add count labels on bars
        for container in ax.containers:
            ax.bar_label(container, fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            self._save_figure(fig, save_name)
        else:
            plt.show()
        
        plt.close()
    
    def plot_classification_report(self, y_true, y_pred, labels: list = None,
                                  save_name: str = None) -> None:
        """
        Plot classification report as heatmap
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Label names
            save_name: Filename to save
        """
        if labels is None:
            labels = CLASS_LABELS
        
        logger.info(f"Creating classification report plot...")
        
        report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
        
        # Extract metrics
        metrics = ['precision', 'recall', 'f1-score']
        report_data = []
        
        for label in labels:
            row = [report[label][metric] for metric in metrics]
            report_data.append(row)
        
        # Plot heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(report_data, annot=True, fmt='.3f', cmap='RdYlGn',
                   xticklabels=metrics, yticklabels=labels, ax=ax, cbar=True,
                   vmin=0, vmax=1)
        
        ax.set_title('Classification Report', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            self._save_figure(fig, save_name)
        else:
            plt.show()
        
        plt.close()
    
    def plot_roc_curves(self, y_true, y_proba, labels: list = None,
                       save_name: str = None) -> None:
        """
        Plot ROC curves for multi-class classification
        
        Args:
            y_true: True labels
            y_proba: Probability predictions
            labels: Label names
            save_name: Filename to save
        """
        if labels is None:
            labels = CLASS_LABELS
        
        logger.info(f"Creating ROC curves plot...")
        
        n_classes = len(labels)
        
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['blue', 'red', 'green']
        
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=colors[i], lw=2,
                   label=f'{labels[i]} (AUC = {roc_auc:.3f})')
        
        # Diagonal line
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        
        ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax.set_title('ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            self._save_figure(fig, save_name)
        else:
            plt.show()
        
        plt.close()
    
    def plot_model_comparison(self, models_results: dict,
                             metric: str = 'f1_score',
                             save_name: str = None) -> None:
        """
        Compare multiple models
        
        Args:
            models_results: Dict with model names and their metrics
            metric: Metric to compare
            save_name: Filename to save
        """
        logger.info(f"Creating model comparison plot...")
        
        model_names = list(models_results.keys())
        scores = [models_results[name].get(metric, 0) for name in model_names]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(model_names, scores, color='steelblue', alpha=0.8, edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_title(f'Model Comparison - {metric.replace(\"_\", \" \").title()}',
                    fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_name:
            self._save_figure(fig, save_name)
        else:
            plt.show()
        
        plt.close()
    
    def plot_feature_importance(self, vectorizer, top_n: int = 20,
                               save_name: str = None) -> None:
        """
        Plot top features (for TF-IDF)
        
        Args:
            vectorizer: TF-IDF or BoW vectorizer
            top_n: Number of top features to show
            save_name: Filename to save
        """
        logger.info(f"Creating feature importance plot...")
        
        feature_names = vectorizer.get_feature_names_out()
        
        # Get weights (for TF-IDF use the idf_ attribute)
        if hasattr(vectorizer, 'idf_'):
            weights = vectorizer.idf_
        else:
            # For BoW, use feature frequency
            weights = np.array(vectorizer.transform(['dummy']).toarray()).mean(axis=0)
        
        # Get top features
        top_indices = np.argsort(weights)[-top_n:][::-1]
        top_features = feature_names[top_indices]
        top_weights = weights[top_indices]
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        bars = ax.barh(range(len(top_features)), top_weights, color='steelblue', alpha=0.8)
        
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.set_xlabel('Weight', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Features', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # Add value labels
        for i, (bar, weight) in enumerate(zip(bars, top_weights)):
            ax.text(weight, bar.get_y() + bar.get_height()/2, f'{weight:.3f}',
                   ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            self._save_figure(fig, save_name)
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def _save_figure(fig, filename: str, format: str = DEFAULT_OUTPUT_FORMAT) -> str:
        """
        Save figure to file
        
        Args:
            fig: Matplotlib figure
            filename: Filename without extension
            format: File format ('pdf', 'png', etc.)
            
        Returns:
            Path where file was saved
        """
        output_path = OUTPUTS_DIR / f"{filename}.{format}"
        fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches='tight')
        logger.info(f"✓ Saved to {output_path}")
        return str(output_path)
    
    def generate_report(self, y_true, y_pred, y_proba = None,
                       labels: list = None, prefix: str = "") -> dict:
        """
        Generate complete evaluation report with visualizations
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Probability predictions (optional)
            labels: Label names
            prefix: Prefix for saved filenames
            
        Returns:
            Dictionary with report summary
        """
        if labels is None:
            labels = CLASS_LABELS
        
        logger.info("Generating complete evaluation report...")
        
        # Confusion matrix
        self.plot_confusion_matrix(y_true, y_pred, labels=labels,
                                  save_name=f"{prefix}confusion_matrix")
        
        # Classification report
        self.plot_classification_report(y_true, y_pred, labels=labels,
                                       save_name=f"{prefix}classification_report")
        
        # ROC curves (if probabilities available)
        if y_proba is not None:
            try:
                self.plot_roc_curves(y_true, y_proba, labels=labels,
                                    save_name=f"{prefix}roc_curves")
            except Exception as e:
                logger.warning(f"Could not plot ROC curves: {e}")
        
        # Get text report
        report = classification_report(y_true, y_pred, target_names=labels)
        
        logger.info(f"\n{report}")
        
        return {'report': report}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with dummy data
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=300, n_features=20, n_classes=3,
                              n_informative=15, random_state=42)
    
    y_pred = np.random.randint(0, 3, 300)
    y_proba = np.random.rand(300, 3)
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
    
    evaluator = Evaluator()
    
    print("\nGenerating visualizations...")
    evaluator.generate_report(y, y_pred, y_proba, prefix="test_")
    print("✓ Visualizations saved to outputs/")
