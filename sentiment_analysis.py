
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("data.csv")

# Show dataset info
print("Dataset Preview:\n", data.head())
print("\nTotal Rows:", len(data))

# Text Preprocessing Function
def preprocess(text):
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    import string
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return text
    return " ".join(words)

# Apply preprocessing
data['clean_text'] = data['text'].apply(preprocess)

# Features and Labels
X = data['clean_text']
y = data['label']

# Convert text to numbers (TF-IDF)
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split data
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(Xtrain, ytrain)

# Predictions
y_pred = model.predict(Xtest)

# Evaluation
print("\nAccuracy:", accuracy_score(ytest, y_pred))
print("\nClassification Report:\n", classification_report(ytest, y_pred))

# User Input Prediction Loop
while True:
    emotion = input("Enter text (or type 'exit'): ")
    
    if emotion.lower() == 'exit':
        print("Exiting program ")
        print("thankyou for using our service")
        break
    
    else:
# Preprocess input
        emotion_analysis = preprocess(emotion)
    
# Vectorize input
        vector = vectorizer.transform([emotion_analysis])
    
# Predict probabilities
    proba = model.predict_proba(vector)

    confidence = max(proba[0])
    prediction = model.predict(vector)[0]
    print("prediction:", prediction)
    print("Confidence:", confidence)
        
    
# Better logic
    if confidence < 0.2:
        print("Sentiment: neutral")
    else:
        print("Sentiment:", prediction)
        
        