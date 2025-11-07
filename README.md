# Machine Learning Pipeline with MLflow

End-to-end ML pipeline with experiment tracking, model versioning, and deployment using MLflow and scikit-learn.

## Features

- Complete ML pipeline (data prep, training, evaluation)
- Experiment tracking with MLflow
- Model versioning and registry
- Hyperparameter tuning
- Feature engineering pipeline
- Model deployment
- A/B testing support
- Performance monitoring

## Technologies

- Python 3.9+
- scikit-learn
- MLflow
- pandas
- XGBoost
- LightGBM

## Project Structure

```
ml-pipeline-mlflow/
├── src/
│   ├── data/
│   │   ├── data_loader.py       # Data loading
│   │   └── preprocessing.py     # Data preprocessing
│   ├── features/
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── train.py             # Model training
│   │   └── evaluate.py          # Model evaluation
│   └── pipeline.py              # Main pipeline
├── notebooks/
│   └── experimentation.ipynb
├── mlruns/                      # MLflow artifacts
├── models/                      # Saved models
├── requirements.txt
└── README.md
```

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Start MLflow UI:
```bash
mlflow ui
```

3. Train a model:
```bash
python src/models/train.py
```

4. Access MLflow UI at: http://localhost:5000

## ML Tasks

- Customer churn prediction
- Sales forecasting
- Product recommendation
- Sentiment analysis

## Author

Alitaha Celebi - Data Engineer / ML Engineer
