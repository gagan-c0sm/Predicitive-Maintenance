"""
Hybrid Neural Network Model Architecture

Combines Feedforward layers with LSTM for time-series failure prediction.

Architecture:
    Input (window of sensor readings)
    ↓
    Feedforward Layer (Linear + ReLU)
    ↓
    LSTM Layer (learns temporal dependencies)
    ↓
    Dense Layers (final feature extraction)
    ↓
    Sigmoid Output (binary failure probability)
"""

import torch
import torch.nn as nn
from typing import Tuple


class HybridLSTMModel(nn.Module):
    """
    Hybrid Neural Network combining feedforward layers and LSTM
    for predictive maintenance task.
    
    The model processes a sequence of sensor readings and predicts
    whether a machine failure will occur (binary classification).
    """
    
    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 64,
        num_lstm_layers: int = 2,
        dropout: float = 0.3
    ):
        """
        Initialize the hybrid LSTM model.
        
        Args:
            input_size: Number of features per timestep (default: 5)
            hidden_size: Number of hidden units in LSTM and dense layers (default: 64)
            num_lstm_layers: Number of stacked LSTM layers (default: 2)
            dropout: Dropout probability for regularization (default: 0.3)
        """
        super(HybridLSTMModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_lstm_layers = num_lstm_layers
        
        print(f"Initializing HybridLSTMModel:")
        print(f"  - Input size (features): {input_size}")
        print(f"  - Hidden size: {hidden_size}")
        print(f"  - LSTM layers: {num_lstm_layers}")
        print(f"  - Dropout: {dropout}")
        
        # Feedforward layer: transforms raw sensor data
        # Input: (batch_size, window_size, input_size)
        self.fc_input = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout_input = nn.Dropout(dropout)
        
        # LSTM layer: learns temporal patterns
        # Bidirectional LSTM for context understanding from both directions
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout if num_lstm_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Dense layers: final feature extraction and classification
        # Input to fc_hidden is hidden_size * 2 because of bidirectional LSTM
        self.fc_hidden = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout_hidden = nn.Dropout(dropout)
        
        self.fc_output = nn.Linear(hidden_size, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using He initialization for ReLU layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.kaiming_normal_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, window_size, input_size)
               representing a batch of sensor reading sequences
        
        Returns:
            Output tensor of shape (batch_size, 1) containing failure probabilities
        """
        # x shape: (batch_size, window_size, input_size)
        
        # Feedforward preprocessing on each timestep
        # Apply linear + ReLU to each timestep independently
        batch_size, seq_len, _ = x.shape
        x_flat = x.reshape(-1, self.input_size)  # (batch_size*window_size, input_size)
        x_processed = self.relu(self.fc_input(x_flat))  # (batch_size*window_size, hidden_size)
        x_processed = self.dropout_input(x_processed)
        x_processed = x_processed.reshape(batch_size, seq_len, self.hidden_size)  # Reshape back
        
        # LSTM layer: processes temporal sequence
        lstm_out, (h_final, c_final) = self.lstm(x_processed)
        # lstm_out: (batch_size, window_size, hidden_size * 2)
        # h_final: (num_layers * 2, batch_size, hidden_size)
        
        # Combine the final hidden states from both directions of the top layer
        # For bidirectional LSTM, the last forward state is at -2, last backward at -1
        hidden_forward = h_final[-2]
        hidden_backward = h_final[-1]
        last_hidden = torch.cat((hidden_forward, hidden_backward), dim=1)  # (batch_size, hidden_size * 2)
        
        # Dense layers for final classification
        x_hidden = self.relu(self.fc_hidden(last_hidden))  # (batch_size, hidden_size)
        x_hidden = self.dropout_hidden(x_hidden)
        
        # Output layer (raw logits for BCEWithLogitsLoss)
        output = self.fc_output(x_hidden)  # (batch_size, 1)
        
        return output
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions on input data (wrapper for forward pass).
        
        Args:
            x: Input tensor
            
        Returns:
            Output probabilities
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class ModelConfig:
    """Configuration class for model hyperparameters."""
    
    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 64,
        num_lstm_layers: int = 2,
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        num_epochs: int = 50,
        device: str = None
    ):
        """Initialize model configuration."""
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_lstm_layers = num_lstm_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    def __repr__(self) -> str:
        """Return string representation of config."""
        return (
            f"ModelConfig(input_size={self.input_size}, "
            f"hidden_size={self.hidden_size}, "
            f"num_lstm_layers={self.num_lstm_layers}, "
            f"dropout={self.dropout}, "
            f"learning_rate={self.learning_rate}, "
            f"batch_size={self.batch_size}, "
            f"num_epochs={self.num_epochs}, "
            f"device={self.device})"
        )


def main():
    """Test the model module."""
    # Create config
    config = ModelConfig()
    print(f"Model Config: {config}\n")
    
    # Create model
    model = HybridLSTMModel(
        input_size=config.input_size,
        hidden_size=config.hidden_size,
        num_lstm_layers=config.num_lstm_layers,
        dropout=config.dropout
    )
    
    # Display model architecture
    print(f"\nModel Architecture:")
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    print(f"\nTesting forward pass...")
    batch_size = 16
    window_size = 10
    x = torch.randn(batch_size, window_size, config.input_size)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Output range: [{y.min():.4f}, {y.max():.4f}]")


if __name__ == "__main__":
    main()
