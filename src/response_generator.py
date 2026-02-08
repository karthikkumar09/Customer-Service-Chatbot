import numpy as np
import json
import random
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

class ResponseGenerator:
    def __init__(self, intents_file):
        self.intents = json.load(open(intents_file))
        self.responses_by_tag = {}
        self._prepare_responses()
        
    def _prepare_responses(self):
        """Prepare response mapping"""
        for intent in self.intents['intents']:
            self.responses_by_tag[intent['tag']] = intent['responses']
    
    def generate_response(self, predicted_intent, confidence_threshold=0.3, confidence=1.0):
        """
        Generate appropriate response based on predicted intent
        
        Args:
            predicted_intent: The predicted intent tag
            confidence_threshold: Minimum confidence to give specific response
            confidence: Model's confidence in prediction
        """
        if confidence < confidence_threshold:
            return "I'm not quite sure I understand. Could you rephrase that?"
        
        if predicted_intent in self.responses_by_tag:
            return random.choice(self.responses_by_tag[predicted_intent])
        else:
            return "I'm sorry, I didn't understand that. Can I help you with something else?"
    
    def get_all_responses_for_intent(self, intent_tag):
        """Get all possible responses for an intent"""
        return self.responses_by_tag.get(intent_tag, [])

# For more advanced LSTM-based response generation (optional enhancement)
class AdvancedResponseLSTM:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.max_len = 50
        
    def build_model(self, vocab_size, embedding_dim=256, lstm_units=512):
        """Build LSTM for sequence-to-sequence response generation"""
        self.model = Sequential([
            Embedding(vocab_size, embedding_dim, input_length=self.max_len),
            LSTM(lstm_units, return_sequences=True),
            Dropout(0.3),
            LSTM(lstm_units),
            Dropout(0.3),
            Dense(vocab_size, activation='softmax')
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model