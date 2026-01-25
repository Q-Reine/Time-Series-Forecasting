# Beijing PM2.5 Air Quality Forecasting  

This project implements a comprehensive air quality forecasting system using various RNN/LSTM architectures to predict PM2.5 concentrations in Beijing.

## Project Overview

This project implements a complete end-to-end pipeline for **forecasting hourly PM2.5 concentrations** in Beijing. It was developed for a Kaggle-style time series forecasting competition and focuses on achieving the lowest possible Root Mean Squared Error (RMSE).

**Main objectives:**

- Perform thorough exploratory data analysis
- Apply advanced time-series preprocessing
- Compare four RNN/LSTM architectures
- Fine-tune hyperparameters and select the best model
- Achieve the lowest RMSE for Kaggle submission predictions

## Key Features & Techniques

### Data
- **Training set**: `train.csv` — 30,676 hourly observations (~2010–2014)
- **Test set**: `test.csv` — 13,148 hourly records for prediction
- **Target variable**: PM2.5 (μg/m³)

### Preprocessing
- Handling of missing values in PM2.5 and weather features
- MinMax scaling applied to all numeric features and target
- One-hot encoding of categorical wind direction (`cbwd` → NW, SE, CV)
- Creation of sliding-window time series sequences (default: 24 hours)

### Exploratory Data Analysis (EDA)
- Summary statistics and data shape inspection
- Correlation analysis and heatmap visualization
- Time series line plots and seasonal decomposition (`seasonal_decompose`)
- Distribution plots for PM2.5 and key meteorological variables

### Models Implemented

| Model                        | Key Architecture Elements                                      | Tuned Hyperparameters     |
|------------------------------|------------------------------------------------------------------|----------------------------|
| Simple LSTM                  | Single LSTM layer → Dense output                                | hidden units (50/100/150) |
| Bidirectional LSTM           | Bidirectional LSTM → Dense                                      | hidden units              |
| GRU                          | Gated Recurrent Unit → Dense                                    | hidden units              |
| LSTM + Multi-Head Attention  | LSTM → MultiHeadAttention → residual Add & LayerNorm → LSTM → Dense | hidden units, heads=2    |

### Training Configuration
- Optimizer: default Adam
- Loss: Mean Squared Error (MSE)
- Metrics: RMSE (after inverse scaling)
- Callbacks:
  - EarlyStopping (patience-based)
  - ReduceLROnPlateau
- Validation split used during training
- Loss curves plotted for every experiment

### Model Selection & Evaluation
- Best model chosen by **lowest validation RMSE**
- Final predictions generated using the winning model

### Prediction & Submission
- Test sequences prepared from the full dataset tail
- Predictions inverse-scaled and rounded to nearest integer
- Values clipped to ≥ 0
- Submission file format: `row ID`, `pm2.5`
- Output file: `subm5_fixed.csv`

## Folder Structure

```
air_quality_forcasting/
├── train.csv
├── test.csv
├── air_quality_forecasting_starter_code.ipynb    ← main notebook
└── subm5_fixed.csv                               ← generated submission
```

**Google Drive path used in notebook:**

```
/content/drive/MyDrive/Kaggle_competition_ML/air_quality_forcasting/
```

## Requirements

```text
Python 3.8+
tensorflow >= 2.10 (or keras standalone)
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
```

Fully compatible with **Google Colab** (includes Drive mounting code).

## How to Use

1. Open `air_quality_forecasting_starter_code.ipynb` in Google Colab or local Jupyter
2. Mount Google Drive (Colab only)
3. Verify train/test files exist in the correct path
4. Run all cells in order
5. Final cell creates `subm5_fixed.csv` in your Drive folder

## Example Results

- Best model: LSTM with Attention
- Best scaled validation RMSE: 0.026540275291641338

