import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load components
model = load_model('models/intent_classifier.h5')
tokenizer = pickle.load(open('models/tokenizer.pkl', 'rb'))
classes = pickle.load(open('models/classes.pkl', 'rb'))

# Test inputs
test_inputs = [
    "hello",
    "hi",
    "where is my order",
    "track my order",
    "what are your store hours",
    "when are you open",
    "do you have this in stock",
    "what payment methods do you accept"
]

print("Testing model predictions:\n")
for text in test_inputs:
    sequence = tokenizer.texts_to_sequences([text.lower()])
    padded = pad_sequences(sequence, maxlen=20, padding='post', truncating='post')
    prediction = model.predict(padded, verbose=0)
    
    max_index = np.argmax(prediction[0])
    predicted_intent = classes[max_index]
    confidence = prediction[0][max_index]
    
    print(f"Input: '{text}'")
    print(f"  → Intent: {predicted_intent}, Confidence: {confidence:.2%}")
    print(f"  → All predictions: {dict(zip(classes, prediction[0]))}")
    print()