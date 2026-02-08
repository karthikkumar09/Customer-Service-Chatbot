import pickle
import numpy as np
import random
from tensorflow.keras.models import load_model

class SimpleChatbot:
    def __init__(self):
        print("Loading chatbot...")
        self.model = load_model('models/simple_chatbot.h5')
        self.vectorizer = pickle.load(open('models/vectorizer.pkl', 'rb'))
        self.label_encoder = pickle.load(open('models/label_encoder.pkl', 'rb'))
        self.intents = pickle.load(open('models/intents.pkl', 'rb'))
        
        # Mock order database
        self.orders = {
            '12345': {'status': 'Shipped', 'eta': 'Feb 10, 2026'},
            '67890': {'status': 'Processing', 'eta': 'Feb 12, 2026'},
            '11111': {'status': 'Delivered', 'eta': 'Feb 05, 2026'},
        }
        
        self.last_intent = None
        print("Chatbot loaded!")
    
    def get_response(self, user_input):
        # Check if user is providing order number (follows order_tracking intent)
        if self.last_intent == 'order_tracking' and user_input.strip().isdigit():
            order_num = user_input.strip()
            if order_num in self.orders:
                order = self.orders[order_num]
                response = f"Order #{order_num}: Status is '{order['status']}'. Expected delivery: {order['eta']}."
            else:
                response = f"Order #{order_num} not found. Please check your order number and try again."
            
            self.last_intent = None
            return {
                'response': response,
                'intent': 'order_tracking_response',
                'confidence': 1.0
            }
        
        # Normal intent prediction
        X = self.vectorizer.transform([user_input.lower()]).toarray()
        prediction = self.model.predict(X, verbose=0)[0]
        max_index = np.argmax(prediction)
        confidence = prediction[max_index]
        predicted_tag = self.label_encoder.inverse_transform([max_index])[0]
        
        # Remember if this was order tracking
        self.last_intent = predicted_tag if predicted_tag == 'order_tracking' else None
        
        # Get response
        if confidence > 0.5:
            for intent in self.intents['intents']:
                if intent['tag'] == predicted_tag:
                    response = random.choice(intent['responses'])
                    break
        else:
            response = "I'm not quite sure I understand. Could you rephrase that?"
        
        return {
            'response': response,
            'intent': predicted_tag,
            'confidence': float(confidence)
        }
    
    def chat(self):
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
            print(f"[Intent: {result['intent']}, Confidence: {result['confidence']:.2%}]\n")

if __name__ == "__main__":
    chatbot = SimpleChatbot()
    chatbot.chat()