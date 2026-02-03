"""
Main script for Movie Review Sentiment Analysis Project
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Import project modules
from src.data_loader import DataLoader
from src.preprocessor import TextPreprocessor
from src.model import SentimentModel
from src.trainer import ModelTrainer
from src.predictor import SentimentPredictor
import config


def main():
    """Main function to run the complete sentiment analysis pipeline"""

    # Ensure UTF-8 output so confidence bars render correctly on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    
    print("\n" + "="*70)
    print("MOVIE REVIEW SENTIMENT ANALYSIS PROJECT")
    print("="*70 + "\n")
    
    # Step 1: Load Data
    print("STEP 1: Loading Data")
    print("-" * 70)
    data_loader = DataLoader()
    df = data_loader.load_or_create_data(num_samples=1000)
    data_loader.get_data_summary()
    
    # Step 2: Split Data
    print("STEP 2: Splitting Data")
    print("-" * 70)
    train_df, test_df = data_loader.split_data(test_size=0.2)
    
    # Step 3: Preprocess Data
    print("\nSTEP 3: Preprocessing Data")
    print("-" * 70)
    preprocessor = TextPreprocessor()
    train_df = preprocessor.preprocess_dataframe(train_df, 'review')
    test_df = preprocessor.preprocess_dataframe(test_df, 'review')
    
    # Further split for validation
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(
        train_df, test_size=0.2, random_state=42, stratify=train_df['sentiment']
    )
    
    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(train_df['sentiment'])
    y_val = le.transform(val_df['sentiment'])
    y_test = le.transform(test_df['sentiment'])
    
    print(f"Training set: {len(train_df)} samples")
    print(f"Validation set: {len(val_df)} samples")
    print(f"Test set: {len(test_df)} samples")
    
    # Step 4: Train Models
    print("\nSTEP 4: Training Models")
    print("-" * 70)
    
    # Train Naive Bayes Model
    print("\n[1] Training Naive Bayes Model")
    nb_model = SentimentModel(model_type='naive_bayes')
    nb_trainer = ModelTrainer(nb_model)
    nb_trainer.train_traditional_model(
        train_df['processed_review'],
        y_train,
        val_df['processed_review'],
        y_val
    )
    
    # Train Logistic Regression Model
    print("\n[2] Training Logistic Regression Model")
    lr_model = SentimentModel(model_type='logistic_regression')
    lr_trainer = ModelTrainer(lr_model)
    lr_trainer.train_traditional_model(
        train_df['processed_review'],
        y_train,
        val_df['processed_review'],
        y_val
    )
    
    # Train SVM Model
    print("\n[3] Training SVM Model")
    svm_model = SentimentModel(model_type='svm')
    svm_trainer = ModelTrainer(svm_model)
    svm_trainer.train_traditional_model(
        train_df['processed_review'],
        y_train,
        val_df['processed_review'],
        y_val
    )
    
    # Step 5: Evaluate Models
    print("\n\nSTEP 5: Evaluating Models")
    print("-" * 70)
    
    # Evaluate Naive Bayes
    print("\n[1] Evaluating Naive Bayes Model")
    X_test_nb = nb_model.vectorize_texts(test_df['processed_review'])
    nb_metrics = nb_trainer.evaluate(X_test_nb, y_test)
    nb_trainer.get_classification_report()
    
    # Evaluate Logistic Regression
    print("\n[2] Evaluating Logistic Regression Model")
    X_test_lr = lr_model.vectorize_texts(test_df['processed_review'])
    lr_metrics = lr_trainer.evaluate(X_test_lr, y_test)
    lr_trainer.get_classification_report()
    
    # Evaluate SVM
    print("\n[3] Evaluating SVM Model")
    X_test_svm = svm_model.vectorize_texts(test_df['processed_review'])
    svm_metrics = svm_trainer.evaluate(X_test_svm, y_test)
    svm_trainer.get_classification_report()
    
    # Step 6: Make Predictions on New Reviews
    print("\n\nSTEP 6: Making Predictions on New Reviews")
    print("-" * 70)
    
    # Use the best model (Logistic Regression typically performs well)
    predictor = SentimentPredictor(lr_model, preprocessor)
    
    # Test reviews
    test_reviews = [
        "This movie was absolutely fantastic! Best film I've seen all year!",
        "Terrible waste of time. Boring and predictable.",
        "It was okay, nothing special but watchable.",
        "Amazing cinematography and excellent plot. Highly recommended!",
        "Worst movie ever. I fell asleep halfway through."
    ]
    
    print("\nTesting predictions on sample reviews:\n")
    for i, review in enumerate(test_reviews, 1):
        print(f"Review {i}:")
        predictor.print_prediction_report(review)
    
    # Step 7: Save Models
    print("\nSTEP 7: Saving Models")
    print("-" * 70)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    
    lr_model.save_model(config.SENTIMENT_MODEL)
    lr_model.save_vectorizer(config.VECTORIZER_MODEL)
    print(f"Model saved to {config.SENTIMENT_MODEL}")
    print(f"Vectorizer saved to {config.VECTORIZER_MODEL}")
    
    # Step 8: Summary
    print("\n\n" + "="*70)
    print("PROJECT SUMMARY")
    print("="*70)
    print(f"\nBest Model Performance:")
    print(f"  Model: Logistic Regression")
    print(f"  Accuracy:  {lr_metrics['accuracy']:.4f}")
    print(f"  Precision: {lr_metrics['precision']:.4f}")
    print(f"  Recall:    {lr_metrics['recall']:.4f}")
    print(f"  F1-Score:  {lr_metrics['f1_score']:.4f}")
    print(f"\nProject files saved in: {config.PROJECT_ROOT}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
