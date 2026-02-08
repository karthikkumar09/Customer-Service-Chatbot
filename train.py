#!/usr/bin/env python3
"""
Complete training pipeline for the customer service chatbot
"""

import os
import sys

def main():
    print("="*60)
    print("CUSTOMER SERVICE CHATBOT TRAINING PIPELINE")
    print("="*60)
    
    # Step 1: Preprocessing
    print("\n[STEP 1] Preprocessing data...")
    from src.preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor('data/intents.json')
    words, classes, documents = preprocessor.preprocess_data()
    X_train, y_train = preprocessor.create_training_data()
    preprocessor.save_preprocessor()
    print("✓ Data preprocessing complete")
    
    # Step 2: Train Intent Classifier
    print("\n[STEP 2] Training intent classification model...")
    import pickle
    from src.intent_classifier import IntentClassifier
    
    tokenizer = pickle.load(open('models/tokenizer.pkl', 'rb'))
    vocab_size = len(tokenizer.word_index) + 1
    
    classifier = IntentClassifier(vocab_size=vocab_size, num_classes=len(classes))
    classifier.build_model(embedding_dim=64, lstm_units=64)
    history = classifier.train(X_train, y_train, epochs=300, batch_size=4)
    classifier.plot_training_history(history)
    classifier.save_model()
    print("✓ Model training complete")
    
    # Step 3: Evaluate Model
    print("\n[STEP 3] Evaluating model...")
    import numpy as np
    
    predictions = classifier.model.predict(X_train)
    predicted_classes = np.argmax(predictions, axis=1)
    accuracy = np.mean(predicted_classes == y_train)
    
    print(f"✓ Training Accuracy: {accuracy*100:.2f}%")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nFiles created:")
    print("  - models/intent_classifier.h5 (trained model)")
    print("  - models/tokenizer.pkl (text tokenizer)")
    print("  - models/words.pkl (vocabulary)")
    print("  - models/classes.pkl (intent classes)")
    print("  - models/training_history.png (training plots)")
    print("\nYou can now run the chatbot:")
    print("  python src/chatbot.py  (CLI version)")
    print("  python app.py          (Web version)")

if __name__ == "__main__":
    main()