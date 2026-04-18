"""
Data loading module for Vietnamese Sentiment Classification
Handles loading and combining data from multiple CSV files
"""
import pandas as pd
import logging
from pathlib import Path
from typing import Tuple, Optional
from src.config import LABEL_MAPPING, TRAIN_DATA_DIR

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and prepare data from CSV files"""
    
    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize DataLoader
        
        Args:
            data_dir: Path to directory containing CSV files. Uses TRAIN_DATA_DIR if None
        """
        self.data_dir = Path(data_dir) if data_dir else TRAIN_DATA_DIR
        
    def load_csv_files(self, pattern: str = "*.csv") -> pd.DataFrame:
        """
        Load and concatenate all CSV files matching pattern
        
        Args:
            pattern: Glob pattern for files to load (default: all CSV files)
            
        Returns:
            Combined DataFrame with all data
        """
        if not self.data_dir.exists():
            logger.warning(f"Data directory {self.data_dir} does not exist")
            return pd.DataFrame()
        
        csv_files = sorted(self.data_dir.glob(pattern))
        if not csv_files:
            logger.warning(f"No CSV files found in {self.data_dir}")
            return pd.DataFrame()
        
        logger.info(f"Found {len(csv_files)} CSV files to load")
        dfs = []
        
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
                logger.info(f"✓ Loaded {file_path.name}: {len(df)} rows")
                dfs.append(df)
            except Exception as e:
                logger.error(f"✗ Failed to load {file_path}: {e}")
                continue
        
        if not dfs:
            logger.error("No data loaded from CSV files")
            return pd.DataFrame()
        
        combined_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Total data combined: {len(combined_df)} rows, {len(combined_df.columns)} columns")
        
        return combined_df
    
    def clean_data(self, df: pd.DataFrame, 
                   drop_columns: Optional[list] = None,
                   required_columns: Optional[list] = None) -> pd.DataFrame:
        """
        Clean data by removing NaN values and unnecessary columns
        
        Args:
            df: DataFrame to clean
            drop_columns: List of column names to drop
            required_columns: List of columns that must have values (drop if any NaN)
            
        Returns:
            Cleaned DataFrame
        """
        original_len = len(df)
        
        # Drop unnecessary columns
        if drop_columns:
            df = df.drop(columns=[col for col in drop_columns if col in df.columns])
            logger.info(f"Dropped columns: {drop_columns}")
        
        # Drop rows with missing values in required columns
        if required_columns:
            df = df.dropna(subset=required_columns)
            logger.info(f"Removed {original_len - len(df)} rows with missing values in {required_columns}")
        else:
            df = df.dropna()
            logger.info(f"Removed {original_len - len(df)} rows with any missing values")
        
        # Remove duplicate rows
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            df = df.drop_duplicates().reset_index(drop=True)
            logger.info(f"Removed {duplicates} duplicate rows")
        
        df.reset_index(drop=True, inplace=True)
        logger.info(f"Final cleaned data: {len(df)} rows")
        
        return df
    
    def split_features_labels(self, df: pd.DataFrame, 
                             text_column: str, 
                             label_column: str) -> Tuple[list, pd.Series]:
        """
        Split DataFrame into text features and labels
        
        Args:
            df: DataFrame to split
            text_column: Name of column containing text
            label_column: Name of column containing labels
            
        Returns:
            Tuple of (text_list, labels_series)
        """
        texts = df[text_column].tolist()
        labels = df[label_column]
        
        logger.info(f"Extracted {len(texts)} texts and {len(labels)} labels")
        
        return texts, labels
    
    def prepare_data(self, 
                    csv_pattern: str = "*.csv",
                    drop_columns: Optional[list] = None,
                    required_columns: Optional[list] = None,
                    text_column: str = "corrected_reviews",
                    label_column: str = "label") -> Tuple[pd.DataFrame, list, pd.Series]:
        """
        Complete pipeline to load, clean, and prepare data
        
        Args:
            csv_pattern: Pattern for CSV files to load
            drop_columns: Columns to drop
            required_columns: Columns that must have values
            text_column: Name of text column
            label_column: Name of label column
            
        Returns:
            Tuple of (dataframe, texts, labels)
        """
        # Load data
        df = self.load_csv_files(csv_pattern)
        if df.empty:
            logger.error("No data to process")
            return df, [], pd.Series()
        
        # Clean data
        if drop_columns is None:
            drop_columns = ['id']
        if required_columns is None:
            required_columns = [text_column, label_column]
        
        df = self.clean_data(df, drop_columns, required_columns)
        
        # Split features and labels
        texts, labels = self.split_features_labels(df, text_column, label_column)
        
        logger.info("✓ Data preparation complete")
        
        return df, texts, labels
    
    def get_label_distribution(self, labels: pd.Series) -> dict:
        """
        Get label distribution statistics
        
        Args:
            labels: Series of labels
            
        Returns:
            Dictionary with label statistics
        """
        distribution = labels.value_counts().to_dict()
        logger.info(f"Label distribution: {distribution}")
        return distribution


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Test data loader
    loader = DataLoader()
    df, texts, labels = loader.prepare_data()
    
    if not df.empty:
        print(f"\n✓ Data loaded successfully")
        print(f"  Total samples: {len(df)}")
        print(f"  Columns: {list(df.columns)}")
        print(f"\nLabel distribution:")
        print(labels.value_counts())
        print(f"\nFirst sample text:")
        print(texts[0][:200] if texts else "No text")
