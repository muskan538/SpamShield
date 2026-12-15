
# 🛡️ SpamShield – SMS Spam Detection System

SpamShield is a Machine Learning-based web application that detects whether an SMS message is Spam or Ham (Genuine).

It uses Natural Language Processing (NLP) and a Multinomial Naive Bayes classifier to analyze text messages and identify potentially unwanted messages.

## 🚀 Features

- SMS spam and ham classification
- Text preprocessing using TF-IDF
- Optimized Multinomial Naive Bayes model
- Hyperparameter tuning for improved spam detection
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
├── train_optimized_model.py
├── compare_models.py
├── SMSSpamCollection
├── spam_model.pkl
├── spam_model_optimized.pkl
├── tfidf_vectorizer.pkl
├── tfidf_vectorizer_optimized.pkl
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
6. Hyperparameter tuning using different alpha values
7. Model evaluation using accuracy, precision, recall, and F1-score
8. Saving the optimized model and vectorizer
9. SMS prediction through Streamlit



## 📊 Model Evaluation

The optimized model was evaluated on a held-out test dataset containing 1,034 SMS messages.

**Test Accuracy: 98.07%**

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Ham | 0.98 | 0.99 | 0.99 |
| Spam | 0.96 | 0.89 | 0.92 |
| Macro Average | 0.97 | 0.94 | 0.95 |
| Weighted Average | 0.98 | 0.98 | 0.98 |

### Confusion Matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 898 | 5 |
| Spam | 15 | 116 |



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

Here is a preview of the SpamShield application:

![SpamShield Application Screenshot](Screenshots/spamshield-demo.png.png)
## 🌐 Live Demo

Try the application here:

[Launch SpamShield](https://spamshield-muskan.streamlit.app/)
