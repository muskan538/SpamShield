
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# 2. Remove duplicate messages
data = data.drop_duplicates()
data = data.reset_index(drop=True)

# 3. Separate features and labels
X = data["message"]
y = data["label"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Convert text into TF-IDF features
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 6. Train optimized model
model = MultinomialNB(alpha=0.1)
model.fit(X_train_tfidf, y_train)

# 7. Evaluate model
y_pred = model.predict(X_test_tfidf)

print("OPTIMIZED SPAMSHIELD MODEL")
print("--------------------------")

print("Accuracy:", round(
    accuracy_score(y_test, y_pred) * 100, 2
), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
))

# 8. Save optimized model separately
joblib.dump(model, "spam_model_optimized.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer_optimized.pkl")

print("\nOptimized model and vectorizer saved successfully!")
