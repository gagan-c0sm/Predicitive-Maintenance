"""
Model Retraining Pipeline

Implements online learning by periodically retraining the model
on newly accumulated streaming data.

Behavior:
- Accumulate new streamed data in buffer
- Monitor buffer size
- When buffer reaches threshold, retrain model on new data
- Overwrite old model with retrained version
- Support for both full retraining and fine-tuning

This enables the system to adapt to concept drift and distribution shifts.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from tqdm import tqdm

from model import HybridLSTMModel, ModelConfig
from dataset import TimeSeriesDataset
from losses import FocalLoss


class RetrainingPipeline:
    """
    Handles periodic retraining of the predictive maintenance model
    on accumulated streaming data.
    """
    
    def __init__(
        self,
        model_path: str,
        config: ModelConfig,
        retrain_threshold: int = 200,
        retrain_epochs: int = 10
    ):
        """
        Initialize the retraining pipeline.
        
        Args:
            model_path: Path to existing trained model
            config: ModelConfig object with hyperparameters
            retrain_threshold: Number of new samples needed to trigger retraining (default: 200)
            retrain_epochs: Number of epochs for retraining (default: 10)
        """
        self.model_path = Path(model_path)
        self.config = config
        self.retrain_threshold = retrain_threshold
        self.retrain_epochs = retrain_epochs
        self.device = torch.device(config.device)
        
        # Load existing model
        self.model = HybridLSTMModel(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_lstm_layers=config.num_lstm_layers,
            dropout=config.dropout
        ).to(self.device)
        
        # Load checkpoint
        if self.model_path.exists():
            checkpoint = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded existing model from: {self.model_path}")
        else:
            print(f"Warning: Model path does not exist: {self.model_path}")
        
        # Loss and optimizer (Criterion initialized during retrain dynamically)
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.learning_rate)
        
        # Accumulated data buffer
        self.buffer_X = []
        self.buffer_y = []
        
        print(f"Retraining pipeline initialized:")
        print(f"  - Retrain threshold: {retrain_threshold} samples")
        print(f"  - Retrain epochs: {retrain_epochs}")
        print(f"  - Device: {self.device}")
    
    def add_samples(self, X: np.ndarray, y: np.ndarray):
        """
        Add new samples to the retraining buffer.
        
        Args:
            X: Feature array of shape (n_samples, n_features)
            y: Label array of shape (n_samples,)
        """
        if len(X) != len(y):
            raise ValueError("X and y must have same number of samples")
        
        self.buffer_X.extend(X)
        self.buffer_y.extend(y)
        
        buffer_size = len(self.buffer_X)
        print(f"Added {len(X)} samples to buffer. Total: {buffer_size}/{self.retrain_threshold}")
    
    def should_retrain(self) -> bool:
        """
        Check if buffer has enough samples to trigger retraining.
        
        Returns:
            True if buffer size >= retrain_threshold
        """
        return len(self.buffer_X) >= self.retrain_threshold
    
    def retrain(self) -> Optional[dict]:
        """
        Retrain the model on accumulated buffered data.
        
        Returns:
            Dictionary with retraining statistics, or None if insufficient data
        """
        if len(self.buffer_X) == 0:
            print("Warning: No data in buffer for retraining")
            return None
        
        print(f"\n{'='*60}")
        print(f"RETRAINING PIPELINE TRIGGERED")
        print(f"{'='*60}")
        print(f"Retraining on {len(self.buffer_X)} new samples\n")
        
        # Convert to numpy arrays
        X_retrain = np.array(self.buffer_X, dtype=np.float32)
        y_retrain = np.array(self.buffer_y, dtype=np.float32)
        
        # Create dataset and dataloader
        retrain_dataset = TimeSeriesDataset(
            features=X_retrain,
            labels=y_retrain,
            window_size=10
        )
        
        retrain_dataloader = DataLoader(
            retrain_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True
        )
        
        # Calculate dynamic pos_weight based on the buffer data
        num_pos = (y_retrain == 1).sum()
        num_neg = (y_retrain == 0).sum()
        # Cap pos_weight at a reasonable max to avoid exploding gradients if failures are completely absent
        pos_weight_val = num_neg / max(1, num_pos)
        pos_weight_val = min(pos_weight_val, 100.0) 
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=self.device)
        criterion = FocalLoss(pos_weight=pos_weight)
        
        print(f"Dynamic pos_weight set to {pos_weight_val:.2f} (Neg: {num_neg}, Pos: {num_pos})")
        
        # Training loop
        self.model.train()
        history = {'loss': []}
        
        progress_bar = tqdm(range(self.retrain_epochs), desc="Retraining")
        for epoch in progress_bar:
            epoch_loss = 0.0
            num_batches = 0
            
            for batch_X, batch_y in retrain_dataloader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device).unsqueeze(1)
                
                # Forward pass
                predictions = self.model(batch_X)
                loss = criterion(predictions, batch_y)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            history['loss'].append(avg_loss)
            progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})
        
        print(f"\nRetraining completed!")
        print(f"Final loss: {history['loss'][-1]:.4f}")
        
        # Save retrained model
        self._save_model()
        
        # Clear buffer
        self.buffer_X = []
        self.buffer_y = []
        print(f"Buffer cleared for next retraining cycle\n")
        
        stats = {
            'num_samples': len(X_retrain),
            'epochs': self.retrain_epochs,
            'final_loss': history['loss'][-1],
            'history': history
        }
        
        return stats
    
    def _save_model(self):
        """Save the retrained model to disk."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'input_size': self.config.input_size,
                'hidden_size': self.config.hidden_size,
                'num_lstm_layers': self.config.num_lstm_layers,
                'dropout': self.config.dropout
            }
        }
        
        torch.save(checkpoint, self.model_path)
        print(f"Retrained model saved to: {self.model_path}")
    
    def get_buffer_status(self) -> dict:
        """
        Get current status of the retraining buffer.
        
        Returns:
            Dictionary with buffer information
        """
        return {
            'buffer_size': len(self.buffer_X),
            'retrain_threshold': self.retrain_threshold,
            'is_ready': self.should_retrain(),
            'samples_needed': max(0, self.retrain_threshold - len(self.buffer_X))
        }


def main():
    """Test the retraining pipeline."""
    print("="*60)
    print("RETRAINING PIPELINE TEST")
    print("="*60 + "\n")
    
    # Configuration
    config = ModelConfig(
        input_size=5,
        hidden_size=64,
        num_lstm_layers=2,
        dropout=0.3,
        learning_rate=1e-3,
        batch_size=32,
        num_epochs=50
    )
    
    # Model path
    model_path = Path(__file__).parent.parent / "models" / "model_latest.pth"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train a model first using train.py")
        return
    
    # Initialize pipeline
    pipeline = RetrainingPipeline(
        model_path=str(model_path),
        config=config,
        retrain_threshold=200,
        retrain_epochs=5
    )
    
    # Simulate accumulating data
    print("Simulating data accumulation for retraining...\n")
    
    np.random.seed(42)
    for i in range(3):
        # Generate synthetic new data
        new_X = np.random.randn(100, 5).astype(np.float32)
        new_y = np.random.randint(0, 2, 100).astype(np.float32)
        
        pipeline.add_samples(new_X, new_y)
        
        # Check if ready to retrain
        status = pipeline.get_buffer_status()
        if pipeline.should_retrain():
            print(f"Retraining threshold reached!")
            stats = pipeline.retrain()
            break
    
    print("="*60)
    print("Retraining pipeline test completed!")
    print("="*60)


if __name__ == "__main__":
    main()
