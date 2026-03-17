"""
Main Predictive Maintenance System Pipeline

Orchestrates the complete system:
1. Initial model training
2. Real-time sensor data streaming
3. Continuous inference on incoming data
4. Data accumulation for retraining
5. Periodic model retraining

This is the main entry point for the predictive maintenance system.
"""

import sys
import time
import numpy as np
import torch
from pathlib import Path
import signal

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from preprocess import DataPreprocessor
from dataset import TimeSeriesDataset
from model import ModelConfig
from train import ModelTrainer
from stream_simulator import StreamSimulator
from inference import InferenceEngine, PredictionResult
from retrain import RetrainingPipeline


class PredictiveMaintenanceSystem:
    """
    Main system orchestrator for predictive maintenance.
    
    Integrates all components: preprocessing, training, streaming,
    inference, and retraining.
    """
    
    def __init__(
        self,
        dataset_path: str,
        model_dir: str = "models",
        stream_delay: float = 0.05,
        retrain_threshold: int = 200
    ):
        """
        Initialize the predictive maintenance system.
        
        Args:
            dataset_path: Path to AI4I dataset CSV file
            model_dir: Directory for model checkpoints
            stream_delay: Simulated sensor delay in seconds
            retrain_threshold: Number of samples before triggering retraining
        """
        self.dataset_path = Path(dataset_path)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.stream_delay = stream_delay
        self.retrain_threshold = retrain_threshold
        
        # Model configuration
        self.config = ModelConfig(
            input_size=5,
            hidden_size=64,
            num_lstm_layers=2,
            dropout=0.3,
            learning_rate=1e-3,
            batch_size=32,
            num_epochs=50,
            device="cuda"  # Use GPU (RTX 4060)
        )
        
        # Statistics
        self.total_predictions = 0
        self.total_failures_detected = 0
        self.total_retrains = 0
        
        print("Predictive Maintenance System initialized")
        print(f"  - Dataset: {self.dataset_path}")
        print(f"  - Model directory: {self.model_dir}")
        print(f"  - Config: {self.config}\n")
    
    def train_initial_model(self) -> bool:
        """
        Train the initial model on the full dataset.
        
        Returns:
            True if training successful, False otherwise
        """
        print("\n" + "="*70)
        print("STAGE 1: INITIAL MODEL TRAINING")
        print("="*70 + "\n")
        
        try:
            # Preprocess data
            preprocessor = DataPreprocessor()
            df = preprocessor.load_dataset(str(self.dataset_path))
            X, y = preprocessor.preprocess(df, fit=True)
            
            # Create dataset
            print("\nCreating time series dataset...")
            train_dataset = TimeSeriesDataset(X, y, window_size=10)
            train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                drop_last=True
            )
            print(f"Data loader created with {len(train_dataloader)} batches\n")
            
            # Train model
            self.trainer = ModelTrainer(self.config, str(self.model_dir))
            self.trainer.train(train_dataloader)
            self.trainer.save_model()
            
            print("✓ Initial model training completed successfully!\n")
            return True
        
        except Exception as e:
            print(f"✗ Error during model training: {e}")
            return False
    
    def start_streaming(self) -> bool:
        """
        Initialize the stream simulator.
        
        Returns:
            True if initialization successful, False otherwise
        """
        print("\n" + "="*70)
        print("STAGE 2: INITIALIZING REAL-TIME STREAM")
        print("="*70 + "\n")
        
        try:
            self.simulator = StreamSimulator(
                csv_path=str(self.dataset_path),
                delay_seconds=self.stream_delay,
                repeat=True
            )
            
            model_path = self.model_dir / "model_latest.pth"
            self.inference_engine = InferenceEngine(
                model_path=str(model_path),
                input_size=self.config.input_size,
                hidden_size=self.config.hidden_size,
                num_lstm_layers=self.config.num_lstm_layers,
                window_size=10
            )
            
            self.retrain_pipeline = RetrainingPipeline(
                model_path=str(model_path),
                config=self.config,
                retrain_threshold=self.retrain_threshold,
                retrain_epochs=10
            )
            
            print("✓ Stream and inference components initialized!\n")
            return True
        
        except Exception as e:
            print(f"✗ Error during stream initialization: {e}")
            return False
    
    def run_streaming_inference(self, num_samples: int = 500, retrain_interval: int = 100):
        """
        Run continuous streaming inference with periodic retraining.
        
        Args:
            num_samples: Number of samples to stream
            retrain_interval: Check retraining threshold every N samples
        """
        print("\n" + "="*70)
        print("STAGE 3: STREAMING INFERENCE & CONTINUOUS LEARNING")
        print("="*70 + "\n")
        
        stream = self.simulator.stream()
        
        print(f"Processing {num_samples} samples with inference...\n")
        print("-" * 70)
        print(f"{'#':<6} {'Status':<12} {'Probability':<15} {'Buffer':<8} {'Retrains':<10}")
        print("-" * 70 + "\n")
        
        samples_since_retrain_check = 0
        
        for sample_idx in range(num_samples):
            try:
                # Get sensor reading from stream
                sensor_data, failure_label = next(stream)
                
                # Add to inference engine
                prediction_prob = self.inference_engine.predict_single(sensor_data)
                
                if prediction_prob is not None:
                    # Create and display result
                    result = PredictionResult(
                        probability=prediction_prob,
                        timestamp=sample_idx,
                        buffer_size=self.inference_engine.buffer.size(),
                        threshold=0.3
                    )
                    
                    # Update statistics
                    self.total_predictions += 1
                    if result.failure_predicted:
                        self.total_failures_detected += 1
                    
                    # Print every 50 samples
                    if sample_idx % 50 == 0:
                        print(result)
                    
                    # Accumulate data for retraining
                    self.retrain_pipeline.add_samples(
                        sensor_data.reshape(1, -1),
                        np.array([failure_label])
                    )
                    
                    samples_since_retrain_check += 1
                    
                    # Check if retraining needed
                    if samples_since_retrain_check >= retrain_interval:
                        samples_since_retrain_check = 0
                        
                        if self.retrain_pipeline.should_retrain():
                            stats = self.retrain_pipeline.retrain()
                            self.total_retrains += 1
                            
                            # Reload the retrained model for inference
                            model_path = self.model_dir / "model_latest.pth"
                            self.inference_engine = InferenceEngine(
                                model_path=str(model_path),
                                input_size=self.config.input_size,
                                hidden_size=self.config.hidden_size,
                                num_lstm_layers=self.config.num_lstm_layers,
                                window_size=10
                            )
                            # Note: Inference engine buffer is reset for next cycle
                            
                            print(f"\n{'='*70}")
                            print(f"[RETRAINING #{self.total_retrains}] Model updated")
                            print(f"  Samples used: {stats['num_samples']}")
                            print(f"  Final loss: {stats['final_loss']:.4f}")
                            print(f"{'='*70}\n")
            
            except StopIteration:
                print("\nStream exhausted")
                break
            except Exception as e:
                print(f"\nError processing sample {sample_idx}: {e}")
                continue
        
        print("\n" + "-" * 70)
        print("Streaming inference completed!")
        print("-" * 70)
    
    def print_summary(self):
        """Print system summary statistics."""
        print("\n" + "="*70)
        print("SYSTEM SUMMARY")
        print("="*70)
        print(f"Total predictions made: {self.total_predictions}")
        print(f"Failures detected: {self.total_failures_detected}")
        print(f"Failure rate: {100.0 * self.total_failures_detected / max(1, self.total_predictions):.2f}%")
        print(f"Model retrains performed: {self.total_retrains}")
        print("="*70 + "\n")


def main():
    """Main execution pipeline."""
    import torch  # Import here for compatibility
    
    print("\n")
    print("█" * 70)
    print("█" + " " * 68 + "█")
    print("█" + "  REAL-TIME PREDICTIVE MAINTENANCE SYSTEM".center(68) + "█")
    print("█" + "  Hybrid LSTM Neural Network Architecture".center(68) + "█")
    print("█" + " " * 68 + "█")
    print("█" * 70)
    
    # Initialize system
    dataset_path = Path(__file__).parent / "data" / "ai4i_dataset.csv"
    
    # Verify dataset exists
    if not dataset_path.exists():
        print(f"\n✗ Error: Dataset not found at {dataset_path}")
        print("Please ensure ai4i_dataset.csv is in the data/ directory")
        return
    
    system = PredictiveMaintenanceSystem(
        dataset_path=str(dataset_path),
        model_dir=str(Path(__file__).parent / "models"),
        stream_delay=0.05,
        retrain_threshold=200
    )
    
    # Stage 1: Train initial model
    if not system.train_initial_model():
        print("✗ Failed to train initial model. Exiting.")
        return
    
    # Stage 2: Initialize streaming
    if not system.start_streaming():
        print("✗ Failed to initialize streaming. Exiting.")
        return
    
    # Stage 3: Run streaming inference with periodic retraining
    try:
        system.run_streaming_inference(
            num_samples=300,  # Process 300 samples
            retrain_interval=50  # Check retraining every 50 samples
        )
    except KeyboardInterrupt:
        print("\n\nStreaming interrupted by user")
    
    # Print final summary
    system.print_summary()
    
    print("✓ Predictive Maintenance System completed successfully!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
