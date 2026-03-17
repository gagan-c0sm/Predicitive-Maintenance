"""
Time Series Dataset Module

Converts flat tabular data into sliding window sequences for LSTM training.
Each 'window' becomes a sequence of consecutive timesteps that the model
learns to predict from.

Example:
    If window_size=10, a dataset with 1000 rows produces 991 sequences.
    Each sequence contains 10 consecutive readings (t to t+9).
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple


class TimeSeriesDataset(Dataset):
    """
    PyTorch Dataset for time series data using sliding windows.
    
    Converts sequences of sensor readings into training pairs where:
    - Input: window of previous readings
    - Target: failure label of the next reading
    """
    
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        window_size: int = 10
    ):
        """
        Initialize the time series dataset.
        
        Args:
            features: Array of shape (n_samples, n_features) with normalized sensor data
            labels: Array of shape (n_samples,) with binary failure labels
            window_size: Number of timesteps in each sliding window (default: 10)
        """
        self.features = features
        self.labels = labels
        self.window_size = window_size
        
        # Validate inputs
        if len(features) != len(labels):
            raise ValueError("Features and labels must have same number of samples")
        
        if window_size < 1:
            raise ValueError("Window size must be at least 1")
        
        if len(features) < window_size:
            raise ValueError(
                f"Not enough samples ({len(features)}) for window size ({window_size})"
            )
        
        print(f"TimeSeriesDataset initialized:")
        print(f"  - Total samples: {len(features)}")
        print(f"  - Window size: {window_size}")
        print(f"  - Sequences created: {len(features) - window_size + 1}")
        print(f"  - Features per timestep: {features.shape[1]}")
    
    def __len__(self) -> int:
        """
        Return the number of sequences available.
        
        Returns:
            Number of valid sliding windows
        """
        return len(self.features) - self.window_size + 1
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sequence and its target label.
        
        Args:
            idx: Index of the sequence to retrieve
            
        Returns:
            Tuple of (input_sequence, target_label) as torch tensors
            
        Raises:
            IndexError: If index is out of bounds
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)-1}]")
        
        # Extract sliding window
        # Input: features from position idx to idx+window_size
        window_features = self.features[idx:idx + self.window_size]
        
        # Target: label at position idx+window_size (the next prediction)
        target_label = self.labels[idx + self.window_size - 1]
        
        # Convert to torch tensors
        # Features shape: (window_size, n_features)
        # Label shape: scalar (0 or 1)
        X = torch.tensor(window_features, dtype=torch.float32)
        y = torch.tensor(target_label, dtype=torch.float32)
        
        return X, y


class StreamingBuffer:
    """
    Maintains a circular buffer of recent sensor readings for streaming inference.
    Used to keep track of incoming data for making predictions and accumulating
    data for periodic retraining.
    """
    
    def __init__(self, max_size: int = 1000):
        """
        Initialize the streaming buffer.
        
        Args:
            max_size: Maximum number of samples to keep in buffer (default: 1000)
        """
        self.max_size = max_size
        self.features_buffer = []
        self.labels_buffer = []
    
    def add(self, feature: np.ndarray, label: float = None):
        """
        Add a new sensor reading to the buffer.
        
        Args:
            feature: Feature vector (1D array of sensor readings)
            label: Optional label for the sample (used during retraining)
        """
        self.features_buffer.append(feature)
        if label is not None:
            self.labels_buffer.append(label)
        
        # Keep buffer size within max_size
        if len(self.features_buffer) > self.max_size:
            self.features_buffer.pop(0)
            if self.labels_buffer:
                self.labels_buffer.pop(0)
    
    def get_features(self) -> np.ndarray:
        """
        Get all features currently in buffer.
        
        Returns:
            Array of shape (buffer_size, n_features)
        """
        if len(self.features_buffer) == 0:
            return np.array([])
        return np.array(self.features_buffer)
    
    def get_labels(self) -> np.ndarray:
        """
        Get all labels currently in buffer.
        
        Returns:
            Array of shape (buffer_size,)
        """
        if len(self.labels_buffer) == 0:
            return np.array([])
        return np.array(self.labels_buffer)
    
    def size(self) -> int:
        """Return current buffer size."""
        return len(self.features_buffer)
    
    def clear(self):
        """Clear the buffer."""
        self.features_buffer = []
        self.labels_buffer = []


def main():
    """Test the dataset module."""
    # Create synthetic data for testing
    n_samples = 100
    n_features = 5
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    y = np.random.randint(0, 2, n_samples).astype(np.float32)
    
    # Create dataset
    train_dataset = TimeSeriesDataset(X, y, window_size=10)
    
    # Test getting samples
    print(f"\nDataset Test:")
    print(f"Dataset length: {len(train_dataset)}")
    
    sample_X, sample_y = train_dataset[0]
    print(f"Sample X shape: {sample_X.shape}")
    print(f"Sample y shape: {sample_y.shape}")
    print(f"Sample y value: {sample_y.item()}")
    
    # Test streaming buffer
    print(f"\nStreaming Buffer Test:")
    buffer = StreamingBuffer(max_size=50)
    for i in range(100):
        feature = np.random.randn(n_features).astype(np.float32)
        buffer.add(feature, label=float(i % 2))
    
    print(f"Buffer size (max 50, after 100 adds): {buffer.size()}")
    print(f"Buffer features shape: {buffer.get_features().shape}")
    print(f"Buffer labels shape: {buffer.get_labels().shape}")


if __name__ == "__main__":
    main()
