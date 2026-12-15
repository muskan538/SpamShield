
import pandas as pd

# Load the SMS dataset
data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display the first five records
print("First 5 messages:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Check the number of spam and ham messages
print("\nMessage Distribution:")
print(data["label"].value_counts())

# Check for missing values
print("\nMissing Values:")
print(data.isnull().sum())



# Check duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Reset row indexes
data = data.reset_index(drop=True)

# Check dataset after cleaning
print("\nDataset after removing duplicates:")
print(data.shape)

print("\nRemaining Duplicate Records:")
print(data.duplicated().sum())


# Analyze message distribution
message_counts = data["label"].value_counts()

print("\nSpam and Ham Message Analysis:")
print("Ham messages:", message_counts["ham"])
print("Spam messages:", message_counts["spam"])

print("\nPercentage Distribution:")
print((message_counts / len(data)) * 100)


from sklearn.model_selection import train_test_split

# Separate input messages and output labels
X = data["message"]
y = data["label"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDataset Splitting:")
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))


from sklearn.feature_extraction.text import TfidfVectorizer

# Convert SMS messages into numerical features
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

# Learn vocabulary from training messages
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing messages using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF Vectorization:")
print("Training data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)
print("Number of words/features:", len(vectorizer.get_feature_names_out()))


from sklearn.naive_bayes import MultinomialNB

# Create the Naive Bayes model
model = MultinomialNB()

# Train the model using training data
model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Predict labels for testing messages
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation Results")
print("------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Display precision, recall and F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


import joblib

# Save the trained model
joblib.dump(model, "spam_model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")
