import json
import numpy as np
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download required NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')  # Add this line
nltk.download('wordnet')
nltk.download('omw-1.4')

class DataPreprocessor:
    def __init__(self, intents_file):
        self.lemmatizer = WordNetLemmatizer()
        self.intents = json.load(open(intents_file))
        self.words = []
        self.classes = []
        self.documents = []
        self.tokenizer = None
        
    def preprocess_data(self):
        """Preprocess the training data"""
        # Extract patterns and intents
        for intent in self.intents['intents']:
            for pattern in intent['patterns']:
                # Tokenize each word
                word_list = nltk.word_tokenize(pattern.lower())
                self.words.extend(word_list)
                
                # Add to documents
                self.documents.append((word_list, intent['tag']))
                
                # Add to classes list
                if intent['tag'] not in self.classes:
                    self.classes.append(intent['tag'])
        
        # Lemmatize and remove duplicates
        self.words = sorted(set([self.lemmatizer.lemmatize(w.lower()) 
                                  for w in self.words if w.isalnum()]))
        self.classes = sorted(set(self.classes))
        
        print(f"Unique words: {len(self.words)}")
        print(f"Intent classes: {len(self.classes)}")
        print(f"Total patterns: {len(self.documents)}")
        
        return self.words, self.classes, self.documents
    
    def create_training_data(self, max_len=20):
        """Create training data for the model"""
        training_sentences = []
        training_labels = []
        
        for doc in self.documents:
            sentence = ' '.join(doc[0])
            training_sentences.append(sentence)
            training_labels.append(self.classes.index(doc[1]))
        
        # Tokenize sentences
        self.tokenizer = Tokenizer(oov_token="<OOV>")
        self.tokenizer.fit_on_texts(training_sentences)
        
        # Convert to sequences
        sequences = self.tokenizer.texts_to_sequences(training_sentences)
        padded_sequences = pad_sequences(sequences, maxlen=max_len, 
                                        padding='post', truncating='post')
        
        # Convert labels to numpy array
        labels = np.array(training_labels)
        
        return padded_sequences, labels
    
    def save_preprocessor(self, words_file='models/words.pkl', 
                         classes_file='models/classes.pkl',
                         tokenizer_file='models/tokenizer.pkl'):
        """Save preprocessed data"""
        pickle.dump(self.words, open(words_file, 'wb'))
        pickle.dump(self.classes, open(classes_file, 'wb'))
        pickle.dump(self.tokenizer, open(tokenizer_file, 'wb'))
        print("Preprocessor data saved!")

if __name__ == "__main__":
    preprocessor = DataPreprocessor('data/intents.json')
    words, classes, documents = preprocessor.preprocess_data()
    X_train, y_train = preprocessor.create_training_data()
    preprocessor.save_preprocessor()
    
    print(f"\nTraining data shape: {X_train.shape}")
    print(f"Labels shape: {y_train.shape}")