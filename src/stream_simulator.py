"""
Real-Time Stream Simulator

Simulates sensor data streaming from the dataset at configurable intervals.

Behavior:
- Iterates through dataset row by row
- Yields one sensor reading at a time
- Simulates real-world sensor delay using time.sleep()
- Configurable delay between readings
- Can be used with inference engine for continuous prediction

This module mimics a machine streaming telemetry data in production.
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path
from typing import Generator, Tuple
from preprocess import DataPreprocessor


class StreamSimulator:
    """
    Simulates real-time sensor data streaming from the AI4I dataset.
    
    Yields preprocessed sensor readings one at a time with simulated
    latency, mimicking production sensor data streaming.
    """
    
    def __init__(
        self,
        csv_path: str,
        delay_seconds: float = 0.1,
        repeat: bool = False
    ):
        """
        Initialize the stream simulator.
        
        Args:
            csv_path: Path to AI4I dataset CSV file
            delay_seconds: Time to wait between yielding readings (default: 0.1 seconds)
            repeat: If True, restart from beginning when dataset ends (default: False)
        """
        self.csv_path = Path(csv_path)
        self.delay_seconds = delay_seconds
        self.repeat = repeat
        
        # Load and preprocess data
        print(f"Initializing stream simulator...")
        self.preprocessor = DataPreprocessor()
        self.df = self.preprocessor.load_dataset(str(self.csv_path))
        
        # Preprocess data (fit on all data)
        self.X, self.y = self.preprocessor.preprocess(self.df, fit=True)
        
        self.sample_count = len(self.X)
        print(f"Stream simulator ready with {self.sample_count} samples")
        print(f"Simulated sensor delay: {self.delay_seconds} seconds")
        print(f"Repeat mode: {self.repeat}\n")
    
    def stream(self) -> Generator[Tuple[np.ndarray, float], None, None]:
        """
        Generate a continuous stream of sensor readings.
        
        Yields:
            Tuple of (sensor_data, machine_failure_label)
            - sensor_data: 1D array of normalized sensor readings
            - machine_failure_label: Binary label (0 or 1)
        """
        current_index = 0
        sample_number = 0
        
        while True:
            # Get current sample
            sensor_data = self.X[current_index]  # Shape: (n_features,)
            failure_label = self.y[current_index]
            
            # Yield the sample
            yield sensor_data, failure_label
            
            sample_number += 1
            current_index += 1
            
            # Check if we've reached the end of dataset
            if current_index >= self.sample_count:
                if self.repeat:
                    print(f"\n[Stream] Dataset repeat: Restarting from beginning...")
                    current_index = 0
                else:
                    print(f"\n[Stream] Dataset exhausted after {sample_number} samples")
                    break
            
            # Simulate sensor reading delay
            time.sleep(self.delay_seconds)
    
    def stream_batch(self, batch_size: int) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate batches of sensor readings.
        
        Args:
            batch_size: Number of samples per batch
            
        Yields:
            Tuple of (sensor_batch, label_batch)
            - sensor_batch: 2D array of shape (batch_size, n_features)
            - label_batch: 1D array of shape (batch_size,)
        """
        current_index = 0
        batch_number = 0
        
        while True:
            # Ensure we have enough samples for a batch
            if current_index + batch_size > self.sample_count:
                if self.repeat:
                    print(f"\n[Stream] Dataset repeat at batch {batch_number}")
                    current_index = 0
                else:
                    # Handle last partial batch
                    remaining = self.sample_count - current_index
                    if remaining > 0:
                        yield self.X[current_index:], self.y[current_index:]
                    print(f"\n[Stream] Dataset exhausted after {batch_number} batches")
                    break
            
            # Extract batch
            batch_X = self.X[current_index:current_index + batch_size]
            batch_y = self.y[current_index:current_index + batch_size]
            
            yield batch_X, batch_y
            
            batch_number += 1
            current_index += batch_size
            
            # Simulate batch processing delay
            time.sleep(self.delay_seconds)
    
    def get_sample_info(self, index: int) -> dict:
        """
        Get information about a specific sample.
        
        Args:
            index: Sample index
            
        Returns:
            Dictionary with sample information
        """
        if index < 0 or index >= self.sample_count:
            raise IndexError(f"Index {index} out of range [0, {self.sample_count-1}]")
        
        return {
            'index': index,
            'features': self.X[index],
            'failure_label': int(self.y[index]),
            'total_samples': self.sample_count
        }
    
    @property
    def num_features(self) -> int:
        """Return number of features per sensor reading."""
        return self.X.shape[1]


def main():
    """Test the stream simulator."""
    # Path to dataset
    dataset_path = Path(__file__).parent.parent / "data" / "ai4i_dataset.csv"
    
    print("="*60)
    print("STREAM SIMULATOR TEST")
    print("="*60 + "\n")
    
    # Initialize simulator
    simulator = StreamSimulator(
        csv_path=str(dataset_path),
        delay_seconds=0.05,
        repeat=False
    )
    
    # Test single sample streaming
    print("Streaming 10 samples with simulated delay:\n")
    stream = simulator.stream()
    
    for i in range(10):
        sensor_data, failure_label = next(stream)
        status = "FAILURE" if failure_label == 1 else "NORMAL"
        print(f"[{i:02d}] Status: {status:10s} | "
              f"Sensors: {sensor_data[:2]} ... | "
              f"Shape: {sensor_data.shape}")
    
    print("\n" + "="*60)
    print("Stream simulator test completed!")
    print("="*60)


if __name__ == "__main__":
    main()
