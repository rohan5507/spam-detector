import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Data
df = pd.DataFrame({
    "message": [
        "Win money now!",
        "Hello, how are you?",
        "Congratulations, you won a prize!",
        "Are you coming to the party?",
        "Claim your FREE reward now! Click here",
        "Can you send me the project report?",
        "Limited offer! Buy now and save 90%!"
    ],
    "label": ["spam", "ham", "spam", "ham", "spam", "ham", "spam"]
})

# Model
model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(df["message"], df["label"])

# UI
st.title("Spam Email Detector 📩")

user_input = st.text_input("Enter your message:")

if st.button("Check"):
    result = model.predict([user_input])[0]
    st.write("Result:", result)