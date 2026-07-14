# ======================================================
# Customer Feedback Sentiment Analysis using NLP
# ======================================================

# ==========================
# Import Libraries
# ==========================

import re
import string
import os
import joblib
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# Download NLTK Resources
# ==========================

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

# ==========================
# Text Cleaning Function
# ==========================

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove @mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtags (# but keep the word)
    text = re.sub(r"#", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra spaces
    text = " ".join(text.split())

    # Tokenize
    words = word_tokenize(text)

    # Remove stopwords
    stop_words = set(stopwords.words("english"))
    words = [word for word in words if word not in stop_words]

    # Lemmatize
    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)


# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("dataset/Tweets.csv")

print("First 5 Rows:")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================
# Keep Required Columns
# ==========================

df = df[["text", "airline_sentiment"]]

df.rename(
    columns={
        "text": "feedback",
        "airline_sentiment": "sentiment"
    },
    inplace=True
)

print("\nDataset After Selecting Columns:")
print(df.head())

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())


# ==========================
# Clean Text
# ==========================

df["clean_feedback"] = df["feedback"].apply(clean_text)

print("\nCleaned Text:")
print(df[["feedback", "clean_feedback"]].head())


# ==========================
# TF-IDF Feature Extraction
# ==========================

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)

X = vectorizer.fit_transform(df["clean_feedback"])
y = df["sentiment"]

print("\nFeature Matrix Shape:")
print(X.shape)


# ==========================
# Train-Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ==========================
# Train Model
# ==========================

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# ==========================
# Predictions
# ==========================

y_pred = model.predict(X_test)


# ==========================
# Evaluation
# ==========================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ==========================
# Save Model
# ==========================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\n✅ Model saved to models/model.pkl")
print("✅ Vectorizer saved to models/vectorizer.pkl")