# Customer Feedback Sentiment Analysis using NLP

## Project Overview

This project is a web-based Natural Language Processing (NLP) application that predicts the sentiment of customer feedback as Positive, Neutral, or Negative.

The system uses text preprocessing, TF-IDF vectorization, and a Logistic Regression machine learning model trained on the Twitter US Airline Sentiment dataset.

The trained model is deployed using Flask, allowing users to enter feedback and receive instant sentiment predictions.


## Features

- Text preprocessing using NLTK
- Stopword removal
- Tokenization
- Lemmatization
- TF-IDF feature extraction
- Logistic Regression classifier
- Flask web application
- Real-time sentiment prediction

---

## Technologies Used

- Python
- Flask
- Scikit-learn
- NLTK
- Pandas
- Joblib
- HTML
- CSS

---

## Dataset

Twitter US Airline Sentiment Dataset

https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

---

## Project Structure

```
Customer-Feedback-Sentiment-Analysis/
│
├── dataset/
│   └── Tweets.csv
│
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── static/
│   └── style.css
│
├── templates/
│   └── index.html
│
├── app.py
├── train_models.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/ps3107/Customer-Feedback-Sentiment-Analysis.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open

```
http://127.0.0.1:8000
```

---

## Model Performance

Accuracy: **78.24%**

The model performs well on negative sentiment and reasonably on neutral and positive sentiment.

---

## Author

Payel Saha
