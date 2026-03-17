"""
Real-Time Inference Engine

Performs continuous inference on streaming sensor data.

Responsibilities:
- Load trained model
- Maintain sliding window of sensor readings
- Accept incoming sensor data
- Generate failure probability predictions
- Support batch and single sample predictions
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

from model import HybridLSTMModel
from dataset import StreamingBuffer


class InferenceEngine:
    """
    Inference engine for real-time failure prediction on streaming data.
    
    Maintains a sliding window of sensor readings and makes predictions
    on incoming data without modifying the trained model.
    """
    
    def __init__(
        self,
        model_path: str,
        input_size: int = 5,
        hidden_size: int = 64,
        num_lstm_layers: int = 2,
        window_size: int = 10,
        device: str = None
    ):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to the saved model checkpoint
            input_size: Number of features per sensor reading
            hidden_size: Hidden size of the model
            num_lstm_layers: Number of LSTM layers
            window_size: Number of timesteps for sliding window
            device: Computation device (cuda or cpu)
        """
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.window_size = window_size
        self.input_size = input_size
        
        # Load model
        self.model = HybridLSTMModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_lstm_layers=num_lstm_layers
        ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Streaming buffer for maintaining sliding window
        self.buffer = StreamingBuffer(max_size=window_size)
        
        print(f"Inference Engine initialized:")
        print(f"  - Model loaded from: {model_path}")
        print(f"  - Device: {self.device}")
        print(f"  - Window size: {window_size}")
        print(f"  - Input features: {input_size}")
    
    def add_sample(self, sensor_data: np.ndarray):
        """
        Add a new sensor reading to the inference buffer.
        
        Args:
            sensor_data: 1D array of sensor readings (shape: (input_size,))
            
        Raises:
            ValueError: If sensor_data shape doesn't match expected input size
        """
        if len(sensor_data) != self.input_size:
            raise ValueError(
                f"Expected sensor data with {self.input_size} features, "
                f"got {len(sensor_data)}"
            )
        
        self.buffer.add(sensor_data)
    
    def is_ready(self) -> bool:
        """
        Check if buffer has enough samples for prediction.
        
        Returns:
            True if buffer has at least window_size samples
        """
        return self.buffer.size() >= self.window_size
    
    def predict(self) -> Optional[float]:
        """
        Make a failure probability prediction on current buffered data.
        
        Returns:
            Failure probability between 0 and 1, or None if not ready
            
        Raises:
            RuntimeError: If buffer doesn't have enough samples
        """
        if not self.is_ready():
            raise RuntimeError(
                f"Not enough samples in buffer. Need {self.window_size}, "
                f"have {self.buffer.size()}"
            )
        
        # Get the last window_size samples from buffer
        features = self.buffer.get_features()
        window = features[-self.window_size:]  # Shape: (window_size, input_size)
        
        # Convert to tensor
        X = torch.tensor(window, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
        X = X.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            output = self.model(X)
        
        probability = torch.sigmoid(output).item()
        return probability
    
    def predict_single(self, sensor_data: np.ndarray) -> Optional[float]:
        """
        Add a sample and attempt prediction in one call.
        
        Args:
            sensor_data: New sensor reading
            
        Returns:
            Failure probability if ready, None if not enough samples yet
        """
        self.add_sample(sensor_data)
        
        if self.is_ready():
            return self.predict()
        return None
    
    def predict_batch(self, sensor_batch: np.ndarray) -> np.ndarray:
        """
        Make predictions on a batch of sequences without updating buffer.
        Useful for offline evaluation.
        
        Args:
            sensor_batch: 3D array of sequences
                         Shape: (batch_size, window_size, input_size)
        
        Returns:
            Array of failure probabilities
        """
        if sensor_batch.shape[1] != self.window_size:
            raise ValueError(
                f"Expected sequences with length {self.window_size}, "
                f"got {sensor_batch.shape[1]}"
            )
        
        if sensor_batch.shape[2] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} features, "
                f"got {sensor_batch.shape[2]}"
            )
        
        X = torch.tensor(sensor_batch, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X)
            probabilities = torch.sigmoid(outputs)
        
        return probabilities.cpu().numpy().flatten()
    
    def reset_buffer(self):
        """Clear the inference buffer."""
        self.buffer.clear()
    
    def get_buffer_status(self) -> dict:
        """
        Get current status of the inference buffer.
        
        Returns:
            Dictionary with buffer information
        """
        return {
            'buffer_size': self.buffer.size(),
            'max_size': self.buffer.max_size,
            'is_ready': self.is_ready(),
            'samples_needed': max(0, self.window_size - self.buffer.size())
        }


class PredictionResult:
    """Container for inference results with metadata."""
    
    def __init__(
        self,
        probability: float,
        timestamp: int,
        buffer_size: int,
        threshold: float = 0.3
    ):
        """
        Initialize prediction result.
        
        Args:
            probability: Failure probability from model
            timestamp: Sample index or timestamp
            buffer_size: Number of samples in buffer
            threshold: Classification threshold for binary decision
        """
        self.probability = probability
        self.timestamp = timestamp
        self.buffer_size = buffer_size
        self.threshold = threshold
        self.failure_predicted = probability >= threshold
    
    def __str__(self) -> str:
        """Return formatted prediction result."""
        status = "FAILURE" if self.failure_predicted else "NORMAL"
        return (
            f"[{self.timestamp:05d}] Status: {status:10s} | "
            f"Probability: {self.probability:.4f} | "
            f"Buffer: {self.buffer_size:3d}"
        )


def main():
    """Test the inference engine."""
    # Path to trained model
    model_path = Path(__file__).parent.parent / "models" / "model_latest.pth"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train a model first using train.py")
        return
    
    print("="*60)
    print("INFERENCE ENGINE TEST")
    print("="*60 + "\n")
    
    # Initialize inference engine
    engine = InferenceEngine(
        model_path=str(model_path),
        input_size=5,
        hidden_size=64,
        num_lstm_layers=2,
        window_size=10
    )
    
    # Simulate streaming inference
    print("Simulating streaming inference with synthetic data...\n")
    
    np.random.seed(42)
    for i in range(20):
        # Simulate sensor reading
        sensor_data = np.random.randn(5).astype(np.float32)
        
        # Add to engine
        result_prob = engine.predict_single(sensor_data)
        
        if result_prob is not None:
            # Create and print result
            result = PredictionResult(
                probability=result_prob,
                timestamp=i,
                buffer_size=engine.buffer.size()
            )
            print(result)
        else:
            status = engine.get_buffer_status()
            print(f"[{i:05d}] Buffer: {status['buffer_size']}/{status['max_size']}")
    
    print("\n" + "="*60)
    print("Inference engine test completed!")
    print("="*60)


if __name__ == "__main__":
    main()
