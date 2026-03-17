"""
Model Training Script

Trains the hybrid LSTM model on the preprocessed AI4I dataset.

Responsibilities:
- Load and preprocess data
- Create PyTorch dataset and dataloader
- Train model for multiple epochs
- Monitor training progress
- Save trained model to disk
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import json

from preprocess import DataPreprocessor
from dataset import TimeSeriesDataset
from model import HybridLSTMModel, ModelConfig
from losses import FocalLoss


class ModelTrainer:
    """Handles model training, validation, and checkpointing."""
    
    def __init__(self, config: ModelConfig, model_dir: str = None, pos_weight: torch.Tensor = None):
        """
        Initialize the trainer.
        
        Args:
            config: ModelConfig object with hyperparameters
            model_dir: Directory to save model checkpoints (default: models/)
            pos_weight: Tensor with weight for positive class
        """
        self.config = config
        self.device = torch.device(config.device)
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).parent.parent / "models"
        self.model_dir.mkdir(exist_ok=True)
        
        # Initialize model
        self.model = HybridLSTMModel(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_lstm_layers=config.num_lstm_layers,
            dropout=config.dropout
        ).to(self.device)
        
        # Loss function for binary classification with class imbalance
        if pos_weight is not None:
            self.criterion = FocalLoss(pos_weight=pos_weight.to(self.device))
        else:
            self.criterion = FocalLoss()
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'epoch': []
        }
        
        print(f"Trainer initialized:")
        print(f"  - Device: {self.device}")
        print(f"  - Model directory: {self.model_dir}")
        print(f"  - Criterion: FocalLoss")
        print(f"  - Optimizer: Adam (lr={config.learning_rate})")
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(dataloader, desc="Training", leave=False)
        
        for batch_X, batch_y in progress_bar:
            # Move data to device
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device).unsqueeze(1)  # Shape: (batch_size, 1)
            
            # Forward pass
            predictions = self.model(batch_X)
            loss = self.criterion(predictions, batch_y)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Accumulate loss
            total_loss += loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(self, train_dataloader: DataLoader) -> dict:
        """
        Train the model for multiple epochs.
        
        Args:
            train_dataloader: Training data loader
            
        Returns:
            Dictionary containing training history
        """
        print(f"\nStarting training for {self.config.num_epochs} epochs...")
        print(f"Batch size: {self.config.batch_size}\n")
        
        for epoch in range(self.config.num_epochs):
            avg_loss = self.train_epoch(train_dataloader)
            
            self.history['train_loss'].append(avg_loss)
            self.history['epoch'].append(epoch + 1)
            
            # Print progress every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{self.config.num_epochs} - "
                      f"Loss: {avg_loss:.4f}")
        
        print(f"\nTraining completed!")
        print(f"Final loss: {self.history['train_loss'][-1]:.4f}")
        
        return self.history
    
    def save_model(self, filename: str = "model_latest.pth"):
        """
        Save model checkpoint to disk.
        
        Args:
            filename: Filename for the checkpoint (default: model_latest.pth)
        """
        checkpoint_path = self.model_dir / filename
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'input_size': self.config.input_size,
                'hidden_size': self.config.hidden_size,
                'num_lstm_layers': self.config.num_lstm_layers,
                'dropout': self.config.dropout
            },
            'history': self.history
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"\nModel saved to: {checkpoint_path}")
    
    def load_model(self, filename: str = "model_latest.pth") -> bool:
        """
        Load model checkpoint from disk.
        
        Args:
            filename: Filename of the checkpoint
            
        Returns:
            True if load successful, False otherwise
        """
        checkpoint_path = self.model_dir / filename
        
        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            return False
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        
        print(f"Model loaded from: {checkpoint_path}")
        return True


def main():
    """Main training pipeline."""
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
    
    # Load and preprocess data
    print("="*60)
    print("PREDICTIVE MAINTENANCE - MODEL TRAINING")
    print("="*60 + "\n")
    
    dataset_path = Path(__file__).parent.parent / "data" / "ai4i_dataset.csv"
    
    preprocessor = DataPreprocessor()
    df = preprocessor.load_dataset(str(dataset_path))
    X, y = preprocessor.preprocess(df, fit=True)
    
    # Create dataset and dataloader
    print("\nCreating time series dataset...")
    train_dataset = TimeSeriesDataset(X, y, window_size=10)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True
    )
    print(f"Data loader created with {len(train_dataloader)} batches\n")
    
    # Calculate pos_weight for class imbalance
    num_pos = (y == 1).sum()
    num_neg = (y == 0).sum()
    pos_weight_val = num_neg / max(1, num_pos)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32)
    print(f"Calculated pos_weight: {pos_weight_val:.2f} (Neg: {num_neg}, Pos: {num_pos})")
    
    # Train model
    trainer = ModelTrainer(config, pos_weight=pos_weight)
    trainer.train(train_dataloader)
    
    # Save model
    trainer.save_model()
    
    print("\n" + "="*60)
    print("Training pipeline completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
