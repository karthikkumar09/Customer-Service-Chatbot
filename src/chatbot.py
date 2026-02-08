import numpy as np
import pickle
import json
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from response_generator import ResponseGenerator

class CustomerServiceChatbot:
    def __init__(self, model_path='models/intent_classifier.h5',
                 tokenizer_path='models/tokenizer.pkl',
                 classes_path='models/classes.pkl',
                 intents_path='data/intents.json'):
        
        print("Loading chatbot components...")
        start_time = time.time()
        
        # Load model and preprocessors
        self.model = load_model(model_path)
        self.tokenizer = pickle.load(open(tokenizer_path, 'rb'))
        self.classes = pickle.load(open(classes_path, 'rb'))
        self.response_generator = ResponseGenerator(intents_path)
        self.max_len = 20
        
        load_time = time.time() - start_time
        print(f"Chatbot loaded in {load_time:.2f} seconds")
        
    def predict_intent(self, user_input):
        """Predict intent from user input"""
        start_time = time.time()
        
        # Preprocess input
        sequence = self.tokenizer.texts_to_sequences([user_input.lower()])
        padded = pad_sequences(sequence, maxlen=self.max_len, 
                              padding='post', truncating='post')
        
        # Predict
        prediction = self.model.predict(padded, verbose=0)
        max_index = np.argmax(prediction[0])
        predicted_intent = self.classes[max_index]
        confidence = prediction[0][max_index]
        
        response_time = time.time() - start_time
        
        return predicted_intent, confidence, response_time
    
    def get_response(self, user_input):
        """Get chatbot response"""
        total_start = time.time()
        
        # Predict intent
        predicted_intent, confidence, pred_time = self.predict_intent(user_input)
        
        # Generate response
        response = self.response_generator.generate_response(
    predicted_intent, 
    confidence=confidence
)
        
        
        total_time = time.time() - total_start
        
        return {
            'response': response,
            'intent': predicted_intent,
            'confidence': float(confidence),
            'response_time': total_time
        }
    
    def chat(self):
        """Interactive chat session"""
        print("\n" + "="*50)
        print("Customer Service Chatbot")
        print("="*50)
        print("Type 'quit' to exit\n")
        
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("Chatbot: Goodbye! Have a great day!")
                break
            
            if not user_input:
                continue
            
            result = self.get_response(user_input)
            
            print(f"Chatbot: {result['response']}")
            print(f"[Intent: {result['intent']}, "
                  f"Confidence: {result['confidence']:.2%}, "
                  f"Time: {result['response_time']:.3f}s]\n")

if __name__ == "__main__":
    chatbot = CustomerServiceChatbot()
    chatbot.chat()