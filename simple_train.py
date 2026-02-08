import json
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import nltk
from nltk.stem import WordNetLemmatizer

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

print("="*60)
print("SIMPLE CHATBOT TRAINING")
print("="*60)

# Load intents
with open('data/intents.json') as f:
    intents = json.load(f)

# Prepare data
lemmatizer = WordNetLemmatizer()
patterns = []
tags = []

for intent in intents['intents']:
    for pattern in intent['patterns']:
        patterns.append(pattern.lower())
        tags.append(intent['tag'])

print(f"\nTotal patterns: {len(patterns)}")
print(f"Total classes: {len(set(tags))}")

# Vectorize patterns
vectorizer = TfidfVectorizer(max_features=200, ngram_range=(1, 2))
X = vectorizer.fit_transform(patterns).toarray()

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(tags)
y_categorical = to_categorical(y)

print(f"Input shape: {X.shape}")
print(f"Output shape: {y_categorical.shape}")

# Build simple neural network
model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(set(tags)), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

# Train

from tensorflow.keras.callbacks import EarlyStopping

print("\nTraining...")
early_stop = EarlyStopping(monitor='loss', patience=50, restore_best_weights=True)

history = model.fit(
    X, y_categorical,
    epochs=1000,
    batch_size=4,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate
print("\n" + "="*60)
train_loss, train_acc = model.evaluate(X, y_categorical, verbose=0)
print(f"✓ Training Accuracy: {train_acc*100:.2f}%")
print("="*60)

# Save everything
import os
os.makedirs('models', exist_ok=True)

model.save('models/simple_chatbot.h5')
pickle.dump(vectorizer, open('models/vectorizer.pkl', 'wb'))
pickle.dump(label_encoder, open('models/label_encoder.pkl', 'wb'))
pickle.dump(intents, open('models/intents.pkl', 'wb'))

print("\nFiles saved:")
print("  - models/simple_chatbot.h5")
print("  - models/vectorizer.pkl")
print("  - models/label_encoder.pkl")
print("  - models/intents.pkl")
print("\nTraining complete! ✓")