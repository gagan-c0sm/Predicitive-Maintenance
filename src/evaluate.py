"""
Model Evaluation Module

Comprehensive evaluation with train-test split and detailed performance metrics.

Responsibilities:
- Split data into train/test sets
- Train and evaluate model
- Compute metrics: accuracy, precision, recall, F1-score, ROC-AUC
- Generate confusion matrix
- Compare train vs test performance
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)
from pathlib import Path
from typing import Tuple, Dict
import json

from preprocess import DataPreprocessor
from dataset import TimeSeriesDataset
from model import HybridLSTMModel, ModelConfig
from train import ModelTrainer
from torch.utils.data import DataLoader
from losses import FocalLoss


class ModelEvaluator:
    """
    Comprehensive model evaluation with train-test split and metrics.
    """
    
    def __init__(self, config: ModelConfig, results_dir: str = None):
        """
        Initialize evaluator.
        
        Args:
            config: ModelConfig with hyperparameters
            results_dir: Directory to save results
        """
        self.config = config
        self.device = torch.device(config.device)
        self.results_dir = Path(results_dir) if results_dir else Path("results")
        self.results_dir.mkdir(exist_ok=True)
        
        # Store metrics
        self.metrics = {}
        self.predictions = {}
        self.true_labels = {}
    
    def train_test_split(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets.
        
        Args:
            features: Feature array
            labels: Label array
            test_size: Fraction for test set (default: 0.2)
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        np.random.seed(random_state)
        n_samples = len(features)
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        
        split_idx = int(n_samples * (1 - test_size))
        
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
        
        X_train = features[train_indices]
        X_test = features[test_indices]
        y_train = labels[train_indices]
        y_test = labels[test_indices]
        
        print(f"\nTrain-Test Split:")
        print(f"  - Total samples: {n_samples}")
        print(f"  - Train set: {len(X_train)} ({100*(1-test_size):.0f}%)")
        print(f"  - Test set: {len(X_test)} ({100*test_size:.0f}%)")
        print(f"  - Train failure rate: {y_train.mean():.2%}")
        print(f"  - Test failure rate: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def evaluate_model(
        self,
        model,
        test_dataloader,
        set_name: str = "Test"
    ) -> Dict:
        """
        Evaluate model on a dataset.
        
        Args:
            model: Trained model
            test_dataloader: DataLoader for evaluation
            set_name: Name of the set (for logging)
            
        Returns:
            Dictionary with metrics
        """
        model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        total_loss = 0.0
        num_batches = 0
        
        criterion = FocalLoss()
        
        with torch.no_grad():
            for batch_X, batch_y in test_dataloader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device).unsqueeze(1)
                
                # Forward pass
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                
                # Accumulate metrics
                total_loss += loss.item()
                num_batches += 1
                
                # Store predictions
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                preds = (probs >= 0.3).astype(int)
                labels = batch_y.cpu().numpy().flatten().astype(int)
                
                all_predictions.extend(preds)
                all_labels.extend(labels)
                all_probabilities.extend(probs)
        
        # Compute metrics
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        
        avg_loss = total_loss / num_batches
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        
        # ROC-AUC (only if we have both classes)
        if len(np.unique(all_labels)) > 1:
            roc_auc = roc_auc_score(all_labels, all_probabilities)
        else:
            roc_auc = np.nan
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist(),
            'n_samples': len(all_labels),
            'n_failures': int(all_labels.sum()),
            'n_normal': int((1 - all_labels).sum())
        }
        
        self.predictions[set_name] = all_predictions
        self.true_labels[set_name] = all_labels
        
        return metrics
    
    def print_metrics(self, metrics: Dict, set_name: str = "Test"):
        """
        Print evaluation metrics in formatted table.
        
        Args:
            metrics: Dictionary of metrics
            set_name: Name of the set
        """
        print(f"\n{set_name} Set Metrics:")
        print("=" * 60)
        print(f"  Loss:        {metrics['loss']:.4f}")
        print(f"  Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"  Precision:   {metrics['precision']:.4f}")
        print(f"  Recall:      {metrics['recall']:.4f}")
        print(f"  F1-Score:    {metrics['f1_score']:.4f}")
        if not np.isnan(metrics['roc_auc']):
            print(f"  ROC-AUC:     {metrics['roc_auc']:.4f}")
        
        # Confusion matrix
        cm = np.array(metrics['confusion_matrix'])
        tn, fp, fn, tp = cm.ravel()
        print(f"\n  Confusion Matrix:")
        print(f"    True Negatives:  {tn}")
        print(f"    False Positives: {fp}")
        print(f"    False Negatives: {fn}")
        print(f"    True Positives:  {tp}")
        
        print(f"\n  Samples: {metrics['n_samples']}")
        print(f"    Normal:   {metrics['n_normal']}")
        print(f"    Failures: {metrics['n_failures']}")
        print("=" * 60)
    
    def compare_metrics(self, train_metrics: Dict, test_metrics: Dict):
        """
        Compare train and test metrics to detect overfitting.
        
        Args:
            train_metrics: Training set metrics
            test_metrics: Test set metrics
        """
        print("\n" + "=" * 60)
        print("TRAIN vs TEST COMPARISON (Overfitting Analysis)")
        print("=" * 60)
        
        metrics_to_compare = ['loss', 'accuracy', 'precision', 'recall', 'f1_score']
        
        print(f"\n{'Metric':<15} {'Train':<12} {'Test':<12} {'Difference':<12}")
        print("-" * 60)
        
        for metric in metrics_to_compare:
            train_val = train_metrics[metric]
            test_val = test_metrics[metric]
            diff = test_val - train_val
            
            # Format based on metric type
            if metric == 'loss':
                print(f"{metric:<15} {train_val:<12.4f} {test_val:<12.4f} {diff:+.4f}")
            else:
                print(f"{metric:<15} {train_val:<12.4f} {test_val:<12.4f} {diff:+.4f}")
        
        print("\nInterpretation:")
        loss_gap = test_metrics['loss'] - train_metrics['loss']
        acc_gap = test_metrics['accuracy'] - train_metrics['accuracy']
        
        if loss_gap > 0.01:
            print("  ⚠️  Model shows signs of OVERFITTING (test loss > train loss)")
        elif abs(acc_gap) < 0.05:
            print("  ✓ Model generalizes well (similar train/test accuracy)")
        else:
            print("  ⚠️  Model may be UNDERFITTING (test accuracy much lower)")
        
        print("=" * 60)
    
    def save_metrics(self, train_metrics: Dict, test_metrics: Dict, filename: str = "metrics.json"):
        """
        Save metrics to JSON file.
        
        Args:
            train_metrics: Training metrics
            test_metrics: Test metrics
            filename: Output filename
        """
        results = {
            'train': train_metrics,
            'test': test_metrics
        }
        
        filepath = self.results_dir / filename
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nMetrics saved to: {filepath}")


def main():
    """Main evaluation pipeline."""
    print("=" * 70)
    print("MODEL EVALUATION WITH TRAIN-TEST SPLIT (NO DATA LEAKAGE)")
    print("=" * 70)
    
    # Configuration
    config = ModelConfig(
        input_size=5,
        hidden_size=64,
        num_lstm_layers=2,
        dropout=0.3,
        learning_rate=1e-3,
        batch_size=32,
        num_epochs=30
    )
    
    # Load dataset
    print("\nLoading dataset...")
    dataset_path = Path(__file__).parent.parent / "data" / "ai4i_dataset.csv"
    
    preprocessor = DataPreprocessor()
    df = preprocessor.load_dataset(str(dataset_path))
    
    # Initialize evaluator
    evaluator = ModelEvaluator(config, results_dir="results")
    
    # IMPORTANT: Train-test split BEFORE preprocessing/normalization
    # to avoid data leakage (scaler must only be fit on training data)
    print("\n" + "=" * 70)
    print("STEP 1: TRAIN-TEST SPLIT (Before Preprocessing)")
    print("=" * 70)
    
    # Get raw features and labels
    raw_features = df[preprocessor.FEATURES].values
    labels = df[preprocessor.TARGET].values
    
    # Remove NaN values
    valid_idx = ~(np.isnan(raw_features).any(axis=1) | np.isnan(labels))
    raw_features = raw_features[valid_idx]
    labels = labels[valid_idx]
    
    # Split BEFORE normalization
    X_train_raw, X_test_raw, y_train, y_test = evaluator.train_test_split(
        raw_features, labels, test_size=0.2, random_state=42
    )
    
    # Now preprocess train and test separately with scaler fit only on train
    print("\n" + "=" * 70)
    print("STEP 2: PREPROCESSING (Scaler fit only on Training Data)")
    print("=" * 70)
    
    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    print("✓ Scaler fitted on training data")
    
    # Apply same scaler to test data (no fitting!)
    X_test = scaler.transform(X_test_raw).astype(np.float32)
    print("✓ Test data transformed with training scaler")
    
    # Convert labels to float32
    y_train = y_train.astype(np.float32)
    y_test = y_test.astype(np.float32)
    
    # Create datasets
    print("\n" + "=" * 70)
    print("STEP 3: CREATE TIME SERIES DATASETS")
    print("=" * 70 + "\n")
    train_dataset = TimeSeriesDataset(X_train, y_train, window_size=10)
    test_dataset = TimeSeriesDataset(X_test, y_test, window_size=10)
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True
    )
    
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False
    )
    
    print(f"Train dataset: {len(train_dataset)} sequences")
    print(f"Test dataset: {len(test_dataset)} sequences")
    
    # Train model
    print("\n" + "=" * 70)
    print("STEP 4: TRAIN MODEL (Only on Training Set - NO data leakage)")
    print("=" * 70)
    
    # Calculate pos_weight for training set class imbalance
    num_pos = (y_train == 1).sum()
    num_neg = (y_train == 0).sum()
    pos_weight_val = num_neg / max(1, num_pos)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32)
    print(f"Calculated pos_weight for training set: {pos_weight_val:.2f} (Neg: {num_neg}, Pos: {num_pos})")
    
    trainer = ModelTrainer(config, model_dir="models", pos_weight=pos_weight)
    trainer.train(train_dataloader)
    trainer.save_model()
    
    # Evaluate
    print("\n" + "=" * 70)
    print("STEP 5: EVALUATE ON UNSEEN DATA")
    print("=" * 70)
    
    train_metrics = evaluator.evaluate_model(
        trainer.model,
        train_dataloader,
        set_name="Train"
    )
    evaluator.print_metrics(train_metrics, "Train")
    
    test_metrics = evaluator.evaluate_model(
        trainer.model,
        test_dataloader,
        set_name="Test"
    )
    evaluator.print_metrics(test_metrics, "Test")
    
    # Compare
    evaluator.compare_metrics(train_metrics, test_metrics)
    
    # Save
    evaluator.save_metrics(train_metrics, test_metrics)
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print("\n✓ Data Integrity Verified:")
    print("  ✓ Train-test split done BEFORE preprocessing")
    print("  ✓ Scaler fit only on training data")
    print("  ✓ Test set completely unseen during training")
    print("  ✓ No data leakage - Results are valid!")
    print("\nResults saved to: results/metrics.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
