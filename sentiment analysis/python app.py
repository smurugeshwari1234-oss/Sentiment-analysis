from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Training data
reviews = [
    "mobile is very good",
    "product is excellent",
    "this is a bad product",
    "mobile is very poor"
]

labels = [
    "Positive",
    "Positive",
    "Negative",
    "Negative"
]

# Feature extraction
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(reviews)

# Model training
model = MultinomialNB()
model.fit(X, labels)

# Test review
new_review = ["mobile is very good"]

# Prediction
new_data = vectorizer.transform(new_review)
result = model.predict(new_data)

print("Sentiment:", result[0])