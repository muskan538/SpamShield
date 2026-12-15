
import streamlit as st
import joblib

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="SpamShield | SMS Security",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

model = joblib.load("spam_model_optimized.pkl")
vectorizer = joblib.load("tfidf_vectorizer_optimized.pkl")

# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- CUSTOM DARK UI ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080e1c, #101b32);
    color: #e5edff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

h1, h2, h3, p, label {
    color: #e5edff !important;
}

.hero {
    background: linear-gradient(120deg, #142849, #102039);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #24456e;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: #61b8ff;
}

.hero-subtitle {
    color: #b6c9e8;
    font-size: 16px;
}

.panel {
    background: #111f35;
    border: 1px solid #263d5d;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 18px;
}

div[data-testid="stTextArea"] textarea {
    background: #0b1628 !important;
    color: #ffffff !important;
    border: 1px solid #31527b !important;
    border-radius: 10px !important;
}

.stButton > button {
    background: linear-gradient(90deg, #087cf0, #00b7d9);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    border: 1px solid #8bdcff;
    color: white;
}

div[data-testid="stMetric"] {
    background: #142641;
    border: 1px solid #31527b;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #61b8ff;
}

div[data-testid="stProgressBar"] > div {
    background-color: #087cf0;
}

div[data-testid="stExpander"] {
    background: #111f35;
    border: 1px solid #263d5d;
    border-radius: 10px;
}

hr {
    border-color: #263d5d;
}

.footer {
    text-align: center;
    color: #8299b9;
    font-size: 13px;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <div class="hero-title">🛡️ SpamShield</div>
    <div class="hero-subtitle">
        Intelligent SMS Spam Detection System
    </div>
    <p>
        Protect yourself from unwanted messages using
        Machine Learning and Natural Language Processing.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- MAIN LAYOUT ----------------

left, right = st.columns([1.5, 1])

with left:
    st.markdown("### 🔍 Message Scanner")
    st.markdown(
        '<div class="panel">Analyze an SMS message to identify '
        'whether it is spam or genuine.</div>',
        unsafe_allow_html=True
    )

    message = st.text_area(
        "Enter your SMS message",
        placeholder="Paste your SMS message here...",
        height=150
    )

    check_button = st.button("🔎 Analyze Message")

with right:
    st.markdown("### ⚙️ System Information")

    st.markdown("""
    <div class="panel">
        <p><b>Algorithm</b><br>Multinomial Naive Bayes</p>
        <p><b>Text Processing</b><br>TF-IDF Vectorization</p>
        <p><b>Application</b><br>Streamlit</p>
        <p><b>Task</b><br>Binary Text Classification</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- PREDICTION ----------------

if check_button:

    if not message.strip():
        st.warning("Please enter a message before analyzing.")

    else:
        message_tfidf = vectorizer.transform([message])

        prediction = model.predict(message_tfidf)[0]

        probabilities = model.predict_proba(message_tfidf)[0]

        confidence = max(probabilities) * 100

        st.divider()
        st.markdown("### 📊 Analysis Result")

        if prediction == "spam":
            st.error("🚨 SPAM DETECTED — This message is classified as spam.")
        else:
            st.success("✅ GENUINE MESSAGE — This message is classified as ham.")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        with col2:
            st.metric(
                "Predicted Category",
                prediction.upper()
            )

        st.markdown("#### Category Probabilities")

        for i, category in enumerate(model.classes_):
            probability = float(probabilities[i])

            st.write(f"**{category.upper()}** — {probability * 100:.2f}%")
            st.progress(probability)

        # Save result in history
        st.session_state.history.append({
            "Message": message,
            "Prediction": prediction.upper(),
            "Confidence": f"{confidence:.2f}%"
        })

# ---------------- MESSAGE HISTORY ----------------

st.divider()
st.markdown("### 📋 Message History")

if st.session_state.history:

    for index, record in enumerate(
        reversed(st.session_state.history), start=1
    ):
        with st.expander(
            f"Message {index} | {record['Prediction']}"
        ):
            st.write("**SMS:**", record["Message"])
            st.write("**Prediction:**", record["Prediction"])
            st.write("**Confidence:**", record["Confidence"])

    if st.button("🗑️ Clear Message History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No messages analyzed yet. Your history will appear here.")

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    SpamShield | Machine Learning Based SMS Security
    <br>
    Built with Python, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)
