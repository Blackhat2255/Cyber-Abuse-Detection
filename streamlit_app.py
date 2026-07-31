import streamlit as st
import joblib

# ==========================
# Load Model
# ==========================
model = joblib.load("Model/cyber_abuse_model.pkl")
vectorizer = joblib.load("Model/tfidf_vectorizer.pkl")

# ==========================
# Page Config
# ==========================
st.set_page_config(
    page_title="Cyber Abuse Detector",
    page_icon="🛡️",
    layout="wide"
)

# ==========================
# Custom CSS
# ==========================
st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#0d1117,#161b22,#21262d);
color:white;
}

.block-container{
padding-top:2rem;
padding-bottom:2rem;
}

.main-title{
text-align:center;
font-size:55px;
font-weight:bold;
color:#58a6ff;
margin-bottom:5px;
}

.subtitle{
text-align:center;
font-size:20px;
color:#c9d1d9;
margin-bottom:35px;
}

.info-box{
background:#161b22;
padding:20px;
border-radius:15px;
border:1px solid #30363d;
}

.result-safe{
background:#0d4429;
padding:20px;
border-radius:12px;
text-align:center;
font-size:28px;
font-weight:bold;
color:#7ee787;
margin-top:20px;
}

.result-abuse{
background:#5a1e1e;
padding:20px;
border-radius:12px;
text-align:center;
font-size:28px;
font-weight:bold;
color:#ff7b72;
margin-top:20px;
}

textarea{
border-radius:12px !important;
background:#0d1117 !important;
color:white !important;
}

.stButton>button{
width:100%;
height:60px;
border-radius:12px;
background:#238636;
color:white;
font-size:20px;
font-weight:bold;
border:none;
transition:0.3s;
}

.stButton>button:hover{
background:#2ea043;
transform:scale(1.02);
}

.footer{
text-align:center;
margin-top:40px;
color:#8b949e;
font-size:15px;
}

.metric-box{
background:#161b22;
padding:20px;
border-radius:12px;
text-align:center;
border:1px solid #30363d;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# Header
# ==========================
st.markdown("<div class='main-title'>🛡 Cyber Abuse Detection System</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Roman Urdu Comment Classification using Machine Learning & NLP</div>", unsafe_allow_html=True)

# ==========================
# Layout
# ==========================
left, right = st.columns([2,1])

# --------------------------
# Left Column
# --------------------------
with left:

    st.subheader("💬 Enter a Comment")

    comment = st.text_area(
        "",
        height=220,
        placeholder="Example:\nTum bohat ache ho\nYa phir koi abusive Roman Urdu sentence..."
    )

    analyze = st.button("🔍 Analyze Text")

    if analyze:

        if comment.strip() == "":
            st.warning("Please enter a comment first.")

        else:

            vector = vectorizer.transform([comment])
            prediction = model.predict(vector)[0]

            if prediction == 1:
                st.markdown("""
                <div class="result-safe">
                ✅ NON-ABUSIVE COMMENT
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown("""
                <div class="result-abuse">
                🚨 ABUSIVE COMMENT DETECTED
                </div>
                """, unsafe_allow_html=True)

# --------------------------
# Right Column
# --------------------------
with right:

    st.markdown("""
    <div class="info-box">

    <h3>📖 About</h3>

    This web application uses a trained Machine Learning model to classify
    Roman Urdu comments into:

    <br><br>

    ✅ Non-Abusive

    🚨 Abusive

    <hr>

    <b>Technology Used</b>

    <ul>
        <li>Python</li>
        <li>Scikit-Learn</li>
        <li>TF-IDF Vectorizer</li>
        <li>Streamlit</li>
    </ul>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class="metric-box">
    <h3>⚡ Model</h3>
    Machine Learning Classifier
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class="metric-box">
    <h3>📝 Input</h3>
    Roman Urdu Text
    </div>
    """, unsafe_allow_html=True)

# ==========================
# Footer
# ==========================
st.markdown("""
<div class="footer">
Made with ❤️ using Streamlit | Machine Learning | Scikit-Learn
</div>
""", unsafe_allow_html=True)