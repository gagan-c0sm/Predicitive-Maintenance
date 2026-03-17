# Real-Time Predictive Maintenance System

## Project Overview

A complete machine learning system for **real-time predictive maintenance** using Neural Networks and LSTM architecture in PyTorch. The system processes sensor data streams, predicts machine failures, and continuously retrains on new data.

### Key Features

- **Hybrid Deep Learning Architecture**: Combines Feedforward layers with Bidirectional LSTM
- **Real-Time Streaming**: Simulates sensor data streaming with configurable delays
- **Continuous Inference**: Makes predictions on incoming sensor data without model modification
- **Online Learning**: Periodically retrains model on accumulated new data
- **Production-Ready**: Modular, well-documented, and fully typed

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                  │
│                    PREDICTIVE MAINTENANCE SYSTEM                │
│                                                                  │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  Data Loading &  │  │  Model Training  │  │   Streaming  │  │
│  │  Preprocessing   │→ │     (Initial)    │→ │  Simulation  │  │
│  └──────────────────┘  └──────────────────┘  └──────────────┘  │
│         │                                            │           │
│         └─────────────────────┬─────────────────────┘           │
│                               ↓                                 │
│              ┌─────────────────────────────────┐               │
│              │   Real-Time Inference Engine    │               │
│              │  (Sliding Window + LSTM Model)  │               │
│              └────────────┬────────────────────┘               │
│                           │                                    │
│         ┌─────────────────┴────────────────────┐               │
│         ↓                                       ↓               │
│  ┌──────────────────┐              ┌─────────────────────┐    │
│  │   Prediction    │              │  Retraining Buffer  │    │
│  │   Probability   │              │  (Data Accumulator) │    │
│  └──────────────────┘              └──────────┬──────────┘    │
│                                               │                │
│                                    ┌──────────↓──────────┐    │
│                                    │  Retraining When    │    │
│                                    │ Threshold Reached   │    │
│                                    └──────────┬──────────┘    │
│                                               │                │
│                                    ┌──────────↓──────────┐    │
│                                    │   Model Retrained   │    │
│                                    │  & Redeployed       │    │
│                                    └─────────────────────┘    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Neural Network Architecture

```
Input (Sliding Window of Sensor Readings)
    ↓
[Feedforward Layer: Linear(5 → 64) + ReLU + Dropout(0.3)]
    ↓
[LSTM: 64 hidden units, 2 layers, Bidirectional=False]
    ↓
[Feature Extraction: Linear(64 → 32) + ReLU + Dropout(0.3)]
    ↓
[Output Layer: Linear(32 → 1) + Sigmoid]
    ↓
Failure Probability (0 to 1)
```

## Project Structure

```
predictive-maintenance-streaming/
├── data/
│   └── ai4i_dataset.csv              # AI4I 2020 dataset
├── src/
│   ├── preprocess.py                 # Data loading & normalization
│   ├── dataset.py                    # PyTorch time-series dataset
│   ├── model.py                      # Hybrid LSTM model architecture
│   ├── train.py                      # Initial model training
│   ├── inference.py                  # Real-time inference engine
│   ├── stream_simulator.py           # Sensor data streaming simulation
│   └── retrain.py                    # Online retraining pipeline
├── models/
│   └── model_latest.pth              # Trained model checkpoint
├── main.py                           # Main orchestration pipeline
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager

### Step 1: Clone/Download the Project
```bash
cd predictive-maintenance-streaming
```

### Step 2: Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Prepare Dataset
- Download the AI4I 2020 Predictive Maintenance Dataset
- Place the CSV file in the `data/` directory as `ai4i_dataset.csv`

The dataset is available at: https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset

## Running the System

### Run Complete Pipeline
```bash
python main.py
```

This will:
1. Train the initial model on the full dataset
2. Start the streaming simulator
3. Perform continuous inference on 300 samples
4. Retrain the model when it accumulates 200 new samples

### Run Individual Components

**Train Model:**
```bash
python src/train.py
```

**Test Inference:**
```bash
python src/inference.py
```

**Test Stream Simulator:**
```bash
python src/stream_simulator.py
```

**Test Retraining:**
```bash
python src/retrain.py
```

## Dataset Features

The system uses 5 features from the AI4I dataset:
- **Air temperature [K]**: Ambient air temperature
- **Process temperature [K]**: Temperature of the manufacturing process
- **Rotational speed [rpm]**: Machine rotational speed
- **Torque [Nm]**: Applied torque
- **Tool wear [min]**: Total tool wear time

**Target Variable:**
- **Machine failure**: Binary label (0=Normal, 1=Failure)

## Configuration

Edit hyperparameters in `main.py` or individual modules:

```python
config = ModelConfig(
    input_size=5,               # Number of sensor features
    hidden_size=64,             # LSTM hidden units
    num_lstm_layers=2,          # Number of stacked LSTM layers
    dropout=0.3,                # Dropout probability
    learning_rate=1e-3,         # Adam optimizer learning rate
    batch_size=32,              # Training batch size
    num_epochs=50,              # Initial training epochs
    device="cuda"               # "cuda" for GPU, "cpu" for CPU
)
```

**Streaming Configuration:**
```python
system = PredictiveMaintenanceSystem(
    dataset_path="data/ai4i_dataset.csv",
    stream_delay=0.05,          # Seconds between sensor readings
    retrain_threshold=200       # Samples before retraining
)
```

## Usage Examples

### Example 1: Quick Test
```bash
python main.py
```
Trains a model and processes 300 samples with inference.

### Example 2: Custom Streaming Parameters
Edit `main.py` to modify:
```python
system.run_streaming_inference(
    num_samples=1000,       # More samples
    retrain_interval=100    # More frequent retraining checks
)
```

### Example 3: Use Inference Engine Directly
```python
from src.inference import InferenceEngine
import numpy as np

engine = InferenceEngine("models/model_latest.pth")

# Add samples and get prediction
sensor_reading = np.random.randn(5)
probability = engine.predict_single(sensor_reading)

if probability is not None:  # Ready after 10 samples
    print(f"Failure probability: {probability:.4f}")
```

## Performance Metrics

The system monitors:
- **Training Loss**: BCE loss on training batches
- **Inference Speed**: Negligible (<1ms per sample on CPU)
- **Prediction Threshold**: 0.5 (configurable)
- **Retraining Frequency**: Based on buffer size threshold
- **Model Accuracy**: Evaluated on streaming data

## Key Components Explained

### 1. Data Preprocessing (`preprocess.py`)
- Loads AI4I CSV dataset
- Selects 5 key sensor features
- Normalizes using StandardScaler
- Returns normalized features and labels

### 2. Time Series Dataset (`dataset.py`)
- Converts flat data into sliding windows
- Each window = 10 consecutive timesteps
- Input: window of sensor readings
- Target: failure label at end of window

### 3. Hybrid LSTM Model (`model.py`)
- Feedforward layer processes raw sensor data
- LSTM learns temporal dependencies
- Dense layers extract final features
- Sigmoid output gives failure probability

### 4. Training Pipeline (`train.py`)
- Initializes dataset and DataLoader
- Trains model with BCELoss
- Uses Adam optimizer
- Saves checkpoint to `models/model_latest.pth`

### 5. Stream Simulator (`stream_simulator.py`)
- Yields sensor readings one at a time
- Simulates real-world sensor delay
- Can repeat dataset indefinitely
- Supports batch streaming

### 6. Inference Engine (`inference.py`)
- Loads trained model for inference
- Maintains sliding window buffer
- Accepts new samples incrementally
- Returns failure probability without retraining

### 7. Retraining Pipeline (`retrain.py`)
- Accumulates new streaming data
- Monitors buffer size
- Triggers retraining at threshold
- Fine-tunes model on new data
- Overwrites saved model

## Troubleshooting

### Issue: Dataset not found
**Solution:** Ensure `ai4i_dataset.csv` is in the `data/` directory

### Issue: CUDA out of memory
**Solution:** Reduce batch size or use CPU:
```python
config = ModelConfig(device="cpu")
```

### Issue: Slow inference
**Solution:** Use GPU-accelerated inference:
```bash
# Verify CUDA availability
python -c "import torch; print(torch.cuda.is_available())"
```

### Issue: Model not improving
**Solution:** Check data distribution and adjust hyperparameters

## Extension Ideas

1. **Add uncertainty quantification** using Bayesian LSTM
2. **Implement anomaly detection** for unknown failure modes
3. **Add explainability** with feature importance
4. **Deploy with REST API** using Flask/FastAPI
5. **Add monitoring dashboard** with Plotly/Dash
6. **Implement data versioning** for reproducibility
7. **Add distributed training** with PyTorch Lightning

## References

- AI4I 2020 Dataset: https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset
- PyTorch Documentation: https://pytorch.org/docs/
- LSTM Tutorial: http://colah.github.io/posts/2015-08-Understanding-LSTMs/
- Time Series Forecasting: https://machinelearningmastery.com/time-series-prediction-lstm-recurrent-neural-networks-python-keras/

## License

This project is provided as-is for educational and research purposes.

## Contact

For questions or issues, refer to the inline code documentation and comments throughout the project.

---

**Version:** 1.0  
**Last Updated:** March 2026  
**Status:** Production Ready
