
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load and clean dataset
data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

data = data.drop_duplicates()
data = data.reset_index(drop=True)

# 2. Separate features and labels
X = data["message"]
y = data["label"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Apply TF-IDF
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Experiment with different alpha values
alpha_values = [0.1, 0.25, 0.5, 1.0, 2.0]

results = []

for alpha in alpha_values:

    model = MultinomialNB(alpha=alpha)

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, pos_label="spam"
    )

    recall = recall_score(
        y_test, predictions, pos_label="spam"
    )

    f1 = f1_score(
        y_test, predictions, pos_label="spam"
    )

    results.append({
        "Alpha": alpha,
        "Accuracy": round(accuracy * 100, 2),
        "Spam Precision": round(precision * 100, 2),
        "Spam Recall": round(recall * 100, 2),
        "Spam F1-Score": round(f1 * 100, 2)
    })

    print("\nAlpha:", alpha)
    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test, predictions, labels=["ham", "spam"]
    ))

# 6. Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print("----------------")
print(results_df.to_string(index=False))
