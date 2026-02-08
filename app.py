from flask import Flask, render_template, request, jsonify
from src.chatbot import CustomerServiceChatbot
import time

app = Flask(__name__)

# Initialize chatbot
print("Initializing chatbot...")
chatbot = CustomerServiceChatbot()
print("Chatbot ready!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        user_message = request.json.get('message', '')
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        # Get response from chatbot
        result = chatbot.get_response(user_message)
        
        return jsonify({
            'response': result['response'],
            'intent': result['intent'],
            'confidence': result['confidence'],
            'response_time': result['response_time']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats')
def stats():
    """Get chatbot statistics"""
    return jsonify({
        'total_intents': len(chatbot.classes),
        'intents': chatbot.classes,
        'model_loaded': True
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)