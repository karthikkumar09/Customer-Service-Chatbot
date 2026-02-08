import numpy as np
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

class IntentClassifier:
    def __init__(self, vocab_size, num_classes, max_len=20):
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.max_len = max_len
        self.model = None
        
    def build_model(self, embedding_dim=64, lstm_units=64):
        """Build LSTM model for intent classification"""
        self.model = Sequential([
            # Embedding layer
            Embedding(input_dim=self.vocab_size, 
                     output_dim=embedding_dim, 
                     input_length=self.max_len),
            
            # LSTM layers
            LSTM(lstm_units, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
            LSTM(lstm_units // 2, dropout=0.2, recurrent_dropout=0.2),
            
            # Dense layers
            Dense(32, activation='relu'),
            Dropout(0.5),
            
            Dense(self.num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(self.model.summary())
        return self.model
    
    def train(self, X_train, y_train, epochs=300, batch_size=4, validation_split=0.15):
        """Train the model"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=1),
            ModelCheckpoint('models/best_intent_model.h5', save_best_only=True, verbose=1)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def plot_training_history(self, history):
        """Plot training history - Text version (no matplotlib)"""
        print("\n=== Training History ===")
        print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
        print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
        print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
        print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
    
    def save_model(self, filepath='models/intent_classifier.h5'):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")

if __name__ == "__main__":
    # Load preprocessed data
    from preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor('data/intents.json')
    words, classes, documents = preprocessor.preprocess_data()
    X_train, y_train = preprocessor.create_training_data()
    
    # Get vocab size
    tokenizer = pickle.load(open('models/tokenizer.pkl', 'rb'))
    vocab_size = len(tokenizer.word_index) + 1
    
    # Build and train model
    classifier = IntentClassifier(vocab_size=vocab_size, 
                                  num_classes=len(classes))
    classifier.build_model()
    history = classifier.train(X_train, y_train, epochs=300)
    classifier.plot_training_history(history)
    classifier.save_model()