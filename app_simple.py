from flask import Flask, render_template, request, jsonify
from simple_chatbot import SimpleChatbot
import time

app = Flask(__name__)

# Initialize chatbot
print("Initializing chatbot...")
chatbot = SimpleChatbot()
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
        start_time = time.time()
        result = chatbot.get_response(user_message)
        response_time = time.time() - start_time
        
        return jsonify({
            'response': result['response'],
            'intent': result['intent'],
            'confidence': result['confidence'],
            'response_time': response_time
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats')
def stats():
    """Get chatbot statistics"""
    return jsonify({
        'total_intents': len(set([i['tag'] for i in chatbot.intents['intents']])),
        'intents': [i['tag'] for i in chatbot.intents['intents']],
        'model_loaded': True
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)