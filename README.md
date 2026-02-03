# Movie Review Sentiment Analysis

A comprehensive Python project for analyzing sentiment in movie reviews using machine learning and deep learning techniques.

## Project Overview

This project implements a complete sentiment analysis pipeline that can classify movie reviews into three categories:
- **Positive** 😊 - Favorable reviews
- **Negative** 😞 - Unfavorable reviews
- **Neutral** 😐 - Mixed or neutral reviews

## Features

### 1. **Data Loading and Generation**
- Generate synthetic movie review datasets
- Load and preprocess data
- Split data into train/validation/test sets
- Detailed data statistics and visualization

### 2. **Text Preprocessing**
- Text cleaning (lowercase, special character removal)
- Tokenization
- Stopword removal
- Lemmatization
- N-gram feature extraction

### 3. **Multiple ML Models**
The project implements and compares several models:
- **Naive Bayes** - Fast baseline model
- **Logistic Regression** - Efficient and interpretable
- **Support Vector Machine (SVM)** - Powerful classifier
- **Random Forest** - Ensemble method
- **LSTM Neural Network** - Deep learning approach

### 4. **Training and Evaluation**
- Model training with cross-validation
- Comprehensive evaluation metrics
  - Accuracy, Precision, Recall, F1-Score
  - Confusion Matrix
  - Classification Report
- Training history visualization (for neural networks)

### 5. **Prediction Interface**
- Single review prediction
- Batch prediction
- Detailed confidence scores
- Sentiment probability distribution

## Project Structure

```
Movie_Review_Sentiment_Analysis/
├── data/
│   ├── raw_reviews.csv              # Raw dataset
│   ├── processed_reviews.csv        # Preprocessed data
│   ├── train_reviews.csv           # Training set
│   └── test_reviews.csv            # Test set
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Data loading and generation
│   ├── preprocessor.py             # Text preprocessing
│   ├── model.py                    # Model implementations
│   ├── trainer.py                  # Training and evaluation
│   └── predictor.py                # Prediction interface
├── models/
│   ├── sentiment_model.pkl         # Trained model
│   ├── tfidf_vectorizer.pkl        # Feature vectorizer
│   └── sentiment_lstm_model.h5     # LSTM model
├── notebooks/
│   └── exploration.ipynb           # Data exploration notebook
├── config.py                       # Configuration settings
├── main.py                         # Main execution script
├── requirements.txt                # Project dependencies
└── README.md                       # This file
```

## Installation

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows
# or
source venv/bin/activate      # On macOS/Linux
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download NLTK data
The project will automatically download required NLTK data on first run. Alternatively, run:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Usage

### Running the Complete Pipeline
```bash
python main.py
```

This will:
1. Generate or load sample movie reviews
2. Preprocess the text data
3. Train multiple sentiment analysis models
4. Evaluate model performance
5. Make predictions on test reviews
6. Save trained models

### Using the Components Separately

#### Data Loading
```python
from src.data_loader import DataLoader

loader = DataLoader()
df = loader.load_or_create_data(num_samples=1000)
train_df, test_df = loader.split_data()
```

#### Text Preprocessing
```python
from src.preprocessor import TextPreprocessor

preprocessor = TextPreprocessor()
cleaned_text = preprocessor.preprocess_text("This movie is amazing!")
```

#### Model Training
```python
from src.model import SentimentModel
from src.trainer import ModelTrainer

model = SentimentModel(model_type='logistic_regression')
trainer = ModelTrainer(model)
trainer.train_traditional_model(X_train, y_train)
metrics = trainer.evaluate(X_test, y_test)
```

#### Making Predictions
```python
from src.predictor import SentimentPredictor

predictor = SentimentPredictor(model, preprocessor)

# Single prediction
sentiment = predictor.predict_sentiment("Great movie!")

# With confidence scores
sentiment, confidence = predictor.predict_sentiment(
    "Great movie!", 
    return_confidence=True
)

# Detailed report
details = predictor.predict_with_details("Great movie!")
```

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | ~85% | ~85% | ~85% | ~85% |
| Logistic Regression | ~87% | ~87% | ~87% | ~87% |
| SVM | ~86% | ~86% | ~86% | ~86% |
| Random Forest | ~85% | ~85% | ~85% | ~85% |
| LSTM | ~88% | ~88% | ~88% | ~88% |

*Note: Actual performance varies based on dataset and hyperparameters*

## Configuration

Edit `config.py` to customize:
- Maximum number of features: `MAX_FEATURES = 5000`
- Model parameters: `BATCH_SIZE`, `EPOCHS`, `LSTM_UNITS`
- Test set size: `TEST_SIZE = 0.2`
- Data paths and file names

## Key Technologies

- **Data Processing**: NumPy, Pandas
- **NLP**: NLTK, Scikit-learn
- **Machine Learning**: Scikit-learn, TensorFlow/Keras
- **Visualization**: Matplotlib, Seaborn

## Example Output

```
Original Review: "This movie was absolutely fantastic! Best film I've seen all year!"

Processed Review: "movie fantastic best film year"

Predicted Sentiment: Positive
Confidence: 94.23%

Confidence Scores:
  Negative   [█                             ] 2.15%
  Neutral    [███                           ] 3.62%
  Positive   [██████████████████████████████] 94.23%
```

## Performance Optimization Tips

1. **Increase training data** - More diverse reviews improve model performance
2. **Tune hyperparameters** - Adjust MAX_FEATURES, EPOCHS, BATCH_SIZE
3. **Use ensemble methods** - Combine multiple models for better predictions
4. **Data augmentation** - Generate synthetic reviews for training
5. **Class balancing** - Ensure balanced sentiment distribution

## Future Enhancements

- [ ] Web interface for predictions
- [ ] Real-time sentiment analysis from movie databases
- [ ] Multi-language support
- [ ] Aspect-based sentiment analysis
- [ ] Fine-tuned transformer models (BERT, RoBERTa)
- [ ] Integration with movie rating APIs

## License

This project is open source and available for educational purposes.

## Author

Created as a Python AIML (Artificial Intelligence and Machine Learning) technical project.

---

**Happy Analyzing!** 🎬🎥
