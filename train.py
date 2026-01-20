import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
import joblib


df = pd.read_csv("data/urls.csv")

print(df.columns)


df = df.dropna()

X = df["url"]
y = df["label"]


vectorizer = CountVectorizer(
    analyzer='char',
    ngram_range=(3,5)
)

X_vectorized = vectorizer.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(" Model Accuracy:", accuracy)


joblib.dump(model, "url_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model & Vectorizer saved successfully")
