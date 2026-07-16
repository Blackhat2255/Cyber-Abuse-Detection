import streamlit as st
import joblib

# -----------------------
# Load Model
# -----------------------
model = joblib.load("Model/cyber_abuse_model.pkl")
vectorizer = joblib.load("Model/tfidf_vectorizer.pkl")

# -----------------------
# Page Settings
# -----------------------
st.set_page_config(
    page_title="Cyber Abuse Detection",
    page_icon="🛡️",
    layout="centered"
)

# -----------------------
# Custom CSS
# -----------------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#0f172a,#1e293b,#334155);
}

.main{
    color:white;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#38bdf8;
}

.subtitle{
    text-align:center;
    color:#cbd5e1;
    font-size:18px;
    margin-bottom:30px;
}

.result-box{
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
}

.footer{
    text-align:center;
    color:#94a3b8;
    margin-top:40px;
    font-size:14px;
}

.stButton>button{
    width:100%;
    height:55px;
    border-radius:12px;
    background:#0ea5e9;
    color:white;
    font-size:20px;
    font-weight:bold;
    border:none;
}

.stButton>button:hover{
    background:#0284c7;
}

textarea{
    border-radius:12px !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------
# Header
# -----------------------

st.markdown("<div class='title'>🛡️ Cyber Abuse Detection</div>", unsafe_allow_html=True)

st.markdown(
"<div class='subtitle'>Machine Learning based Roman Urdu Comment Analyzer</div>",
unsafe_allow_html=True
)

# -----------------------
# Sidebar
# -----------------------

with st.sidebar:

    st.header("ℹ️ About")

    st.write("""
This application detects whether a Roman Urdu comment is:

- 🚨 Abusive
- ✅ Non-Abusive

using Machine Learning and NLP.
""")

# -----------------------
# Input
# -----------------------

comment = st.text_area(
"💬 Enter Roman Urdu Comment",
placeholder="Example: tum bohat ache ho",
height=170
)

# -----------------------
# Prediction
# -----------------------

if st.button("🔍 Analyze Comment"):

    if comment.strip()=="":

        st.warning("Please enter a comment.")

    else:

        vector = vectorizer.transform([comment])

        prediction = model.predict(vector)[0]

        st.write("")

        if prediction==1:

            st.success("✅ Non-Abusive Comment")


        else:

             st.error("🚨 Abusive Comment Detected")
            

      

# -----------------------
# Footer
# -----------------------

st.markdown(
"""
<div class='footer'>

Developed using ❤️ Streamlit | Machine Learning | Scikit-Learn

</div>
""",
unsafe_allow_html=True
)