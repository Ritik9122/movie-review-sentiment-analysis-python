"""
Configuration file for Movie Review Sentiment Analysis Project
"""

import os

# Project Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Data Files
RAW_DATA_FILE = os.path.join(DATA_DIR, 'raw_reviews.csv')
PROCESSED_DATA_FILE = os.path.join(DATA_DIR, 'processed_reviews.csv')
TRAIN_DATA_FILE = os.path.join(DATA_DIR, 'train_reviews.csv')
TEST_DATA_FILE = os.path.join(DATA_DIR, 'test_reviews.csv')

# Model Files
VECTORIZER_MODEL = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
SENTIMENT_MODEL = os.path.join(MODELS_DIR, 'sentiment_model.pkl')
LSTM_MODEL = os.path.join(MODELS_DIR, 'sentiment_lstm_model.h5')

# Model Parameters
MAX_FEATURES = 5000
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 128
LSTM_UNITS = 64
BATCH_SIZE = 32
EPOCHS = 10
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Sentiment Labels
SENTIMENT_LABELS = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
SENTIMENT_TO_LABEL = {'negative': 0, 'neutral': 1, 'positive': 2}
