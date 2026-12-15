
# 🛡️ SpamShield – SMS Spam Detection System

SpamShield is a Machine Learning-based web application that detects whether an SMS message is Spam or Ham (Genuine).

It uses Natural Language Processing (NLP) and a Multinomial Naive Bayes classifier to analyze text messages and identify potentially unwanted messages.

## 🚀 Features

- SMS spam and ham classification
- Text preprocessing using TF-IDF
- Multinomial Naive Bayes model
- Prediction confidence display
- Spam and ham probability scores
- Message analysis history
- Dark-themed Streamlit interface

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
- Joblib

## 📂 Project Structure

```text
SpamShield/
│
├── Screenshots/
│   └── spamshield-demo.png.png
├── app.py
├── train_model.py
├── SMSSpamCollection
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/muskan538/SpamShield.git
```

### 2. Navigate to the project folder

```bash
cd SpamShield
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🧠 Machine Learning Workflow

1. Dataset loading and exploration
2. Data cleaning and duplicate removal
3. Train-test splitting
4. Text vectorization using TF-IDF
5. Model training using Multinomial Naive Bayes
6. Model evaluation
7. Saving the trained model and vectorizer
8. SMS prediction through Streamlit

## 📊 Model Evaluation

## 📊 Model Evaluation

The model was evaluated on a held-out test dataset containing 1,034 SMS messages.

**Test Accuracy: 96.71%**

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Ham | 0.96 | 1.00 | 0.98 |
| Spam | 1.00 | 0.74 | 0.85 |
| Macro Average | 0.98 | 0.87 | 0.92 |
| Weighted Average | 0.97 | 0.97 | 0.96 |

### Confusion Matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 903 | 0 |
| Spam | 34 | 97 |

The model correctly classified 1,000 out of 1,034 test messages. It identified 97 spam messages while missing 34 actual spam messages.

## 🎯 Project Objective

The objective of SpamShield is to demonstrate how Machine Learning and NLP can be used to build a practical text classification application that helps identify unwanted SMS messages.

## 👩‍💻 Author

Muskan Sharma
B.Tech – Computer Science and Engineering


## 📚 Dataset and Attribution

This project uses the SMS Spam Collection dataset from the UCI Machine Learning Repository.

**Creators:** Tiago Almeida and José Hidalgo (2011)

**Source:** https://doi.org/10.24432/C5CC84

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0).

---

## 📸 Application Preview

## 📸 Application Preview

Here is a preview of the SpamShield application:

![SpamShield Application Screenshot](Screenshots/spamshield-demo.png.png)
## 🌐 Live Demo

Try the application here:

[Launch SpamShield](https://spamshield-muskan.streamlit.app/)