"""
Data Preprocessing Module for AI4I Predictive Maintenance Dataset

Responsibilities:
- Load AI4I dataset from CSV
- Select relevant features for maintenance prediction
- Normalize features using StandardScaler
- Return processed features and labels
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from pathlib import Path
from typing import Tuple


class DataPreprocessor:
    """
    Handles data loading, feature selection, and normalization
    for the AI4I predictive maintenance dataset.
    """
    
    # Features selected for the model
    FEATURES = [
        'Air temperature [K]',
        'Process temperature [K]',
        'Rotational speed [rpm]',
        'Torque [Nm]',
        'Tool wear [min]'
    ]
    
    # Target variable
    TARGET = 'Machine failure'
    
    def __init__(self):
        """Initialize the preprocessor with scalers."""
        self.feature_scaler = StandardScaler()
        self.is_fitted = False
    
    def load_dataset(self, csv_path: str) -> pd.DataFrame:
        """
        Load the AI4I dataset from CSV file.
        
        Args:
            csv_path: Path to the CSV file containing the dataset
            
        Returns:
            DataFrame containing the loaded dataset
        """
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
        print(f"Loading dataset from {csv_path}...")
        df = pd.read_csv(csv_path)
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess the dataset: select features, normalize, and extract labels.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler (True for training data, False for inference)
            
        Returns:
            Tuple of (normalized_features, labels) as numpy arrays
        """
        # Select features
        X = df[self.FEATURES].values
        y = df[self.TARGET].values
        
        # Remove any NaN values
        valid_idx = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[valid_idx]
        y = y[valid_idx]
        
        print(f"Selected features: {self.FEATURES}")
        print(f"Valid samples after cleaning: {len(X)}")
        
        # Normalize features
        if fit:
            X_normalized = self.feature_scaler.fit_transform(X)
            self.is_fitted = True
            print(f"Feature scaler fitted with {len(X)} samples")
            
            # Apply SMOTE oversampling only during training (fit=True)
            print("Applying SMOTE to balance the training classes...")
            smote = SMOTE(random_state=42)
            X_normalized, y = smote.fit_resample(X_normalized, y)
            print(f"SMOTE applied. New shape: {X_normalized.shape}")
        else:
            if not self.is_fitted:
                raise ValueError("Scaler not fitted yet. Call preprocess with fit=True first.")
            X_normalized = self.feature_scaler.transform(X)
        
        print(f"Feature normalization completed. Shape: {X_normalized.shape}")
        print(f"Label distribution: {np.bincount(y.astype(int))}")
        
        return X_normalized.astype(np.float32), y.astype(np.float32)
    
    def get_scaler_params(self) -> dict:
        """
        Get the fitted scaler parameters for later use.
        
        Returns:
            Dictionary containing scaler mean and scale
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted yet")
        return {
            'mean': self.feature_scaler.mean_,
            'scale': self.feature_scaler.scale_
        }


def main():
    """Test the preprocessing module."""
    # Path to dataset (relative to project root)
    dataset_path = Path(__file__).parent.parent / 'data' / 'ai4i_dataset.csv'
    
    preprocessor = DataPreprocessor()
    df = preprocessor.load_dataset(str(dataset_path))
    X, y = preprocessor.preprocess(df, fit=True)
    
    print(f"\nPreprocessing complete!")
    print(f"Features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Failure rate: {y.mean():.2%}")


if __name__ == "__main__":
    main()
