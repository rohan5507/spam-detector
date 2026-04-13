import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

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

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42
)

model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("CV Score:", cross_val_score(model, df["message"], df["label"], cv=3).mean())
print(classification_report(y_test, y_pred))

print("Prediction:", model.predict(["You won a free iPhone! Click now"])[0])