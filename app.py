import streamlit as st
import pickle
import string
import pandas as pd

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="EmotionSense AI",
    page_icon="🧠",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.stApp{
    background-color:#0e1117;
}

.main-title{
    text-align:center;
    font-size:60px;
    font-weight:bold;
    background: linear-gradient(90deg,#00d4ff,#7b2ff7);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

.sub-title{
    text-align:center;
    color:#c9d1d9;
    font-size:20px;
}

.result-card{
    background:#161b22;
    padding:25px;
    border-radius:20px;
    text-align:center;
    border:2px solid #00d4ff;
}

.footer{
    text-align:center;
    color:gray;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL FILES
# =========================

model = pickle.load(open("emotion_model.pkl","rb"))
vectorizer = pickle.load(open("tfidf.pkl","rb"))
emotion_map = pickle.load(open("emotion_map.pkl","rb"))

reverse_map = {v:k for k,v in emotion_map.items()}

# =========================
# TEXT CLEANING
# =========================

def clean_text(txt):

    txt = txt.lower()

    txt = txt.translate(
        str.maketrans('', '', string.punctuation)
    )

    txt = ''.join(
        ch for ch in txt if not ch.isdigit()
    )

    txt = ''.join(
        ch for ch in txt if ch.isascii()
    )

    return txt

# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.title("😊 EmotionSense AI")

    st.success("Model: Logistic Regression")

    st.info("Vectorizer: TF-IDF")

    st.info("Task: Emotion Detection")

    st.info("Developer: Ajay Kumar")

    st.markdown("---")

    st.subheader("Supported Emotions")

    st.write("😊 Joy")
    st.write("😢 Sadness")
    st.write("😠 Anger")
    st.write("😨 Fear")
    st.write("❤️ Love")
    st.write("😲 Surprise")

# =========================
# HEADER
# =========================

st.markdown(
"""
<h1 class="main-title">
🧠 EmotionSense AI
</h1>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<p class="sub-title">
Understand Human Emotions Using NLP & Machine Learning
</p>
""",
unsafe_allow_html=True
)

st.markdown("---")

# =========================
# EXAMPLE TEXTS
# =========================

st.subheader("📝 Try Sample Texts")

col1,col2,col3 = st.columns(3)

with col1:
    st.code("I got selected for my dream company today.")

with col2:
    st.code("I failed my final exam and feel terrible.")

with col3:
    st.code("I am extremely angry about this situation.")

st.markdown("---")

# =========================
# INPUT BOX
# =========================

user_text = st.text_area(
    "✍ Enter Text",
    height=200,
    placeholder="Example: I got selected for my dream internship today..."
)

# =========================
# PREDICTION
# =========================

if st.button("🚀 Predict Emotion", use_container_width=True):

    if user_text.strip() == "":
        st.warning("Please enter some text.")

    else:

        cleaned = clean_text(user_text)

        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]

        probs = model.predict_proba(vector)[0]

        confidence = probs.max() * 100

        emotion = reverse_map[prediction]

        emoji_dict = {
            "joy":"😊",
            "sadness":"😢",
            "anger":"😠",
            "fear":"😨",
            "love":"❤️",
            "surprise":"😲"
        }

        emoji = emoji_dict.get(emotion,"🤖")

        st.markdown("---")

        col1,col2 = st.columns([1,1])

        # =====================
        # RESULT
        # =====================

        with col1:

            st.markdown("## 🎯 Prediction Result")

            st.markdown(
            f"""
            <div class="result-card">
                <h1>{emoji}</h1>
                <h2>{emotion.upper()}</h2>
            </div>
            """,
            unsafe_allow_html=True
            )

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

            st.progress(int(confidence))

        # =====================
        # CHART
        # =====================

        with col2:

            st.markdown("## 📊 Emotion Probability")

            emotion_probs = pd.DataFrame({
                "Emotion":[reverse_map[i] for i in range(len(probs))],
                "Probability": probs
            })

            st.bar_chart(
                emotion_probs.set_index("Emotion")
            )

        st.markdown("---")

       
# =========================
# FOOTER
# =========================

st.markdown("---")

st.markdown(
"""
<div class="footer">
Built with ❤️ using NLP, TF-IDF and Logistic Regression<br>
Developed by Ajay Kumar
</div>
""",
unsafe_allow_html=True
)