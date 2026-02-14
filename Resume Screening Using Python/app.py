import streamlit as st
import pickle
import re
import nltk
import fitz  # PyMuPDF

# Page config (Modern UI)
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="centered"
)

# Download NLTK safely
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Load models
clf = pickle.load(open('clf.pkl','rb'))
tfidf = pickle.load(open('tfidf.pkl','rb'))

# Clean resume function
def cleanResume(text):
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'RT|cc', ' ', text)
    text = re.sub(r'#\S+', ' ', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub(r'[^A-Za-z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower()

# Extract PDF text
def extract_text_from_pdf(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    return " ".join(page.get_text() for page in doc)

# Category mapping
category_mapping = {
    19: "HR",
    13: "DESIGNER",
    20: "INFORMATION-TECHNOLOGY",
    23: "TEACHER",
    1: "ADVOCATE",
    9: "BUSINESS-DEVELOPMENT",
    18: "HEALTHCARE",
    17: "FITNESS",
    2: "AGRICULTURE",
    8: "BPO",
    22: "SALES",
    12: "CONSULTANT",
    14: "DIGITAL-MEDIA",
    5: "AUTOMOBILE",
    10: "CHEF",
    16: "FINANCE",
    3: "APPAREL",
    15: "ENGINEERING",
    0: "ACCOUNTANT",
    11: "CONSTRUCTION",
    21: "PUBLIC-RELATIONS",
    7: "BANKING",
    4: "ARTS",
    6: "AVIATION"
}

# App UI
st.markdown("<h1 style='text-align:center;'>🤖 AI Resume Screening System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>Upload a resume and let AI classify the job domain</p>", unsafe_allow_html=True)

st.write("---")

upload_file = st.file_uploader("📤 Upload Resume (PDF or TXT)", type=["pdf", "txt"])

if upload_file is not None:
    file_bytes = upload_file.read()
    file_type = upload_file.type

    with st.spinner("🔍 Analyzing resume..."):
        # Extract text
        if file_type == "application/pdf":
            resume_text = extract_text_from_pdf(file_bytes)
        else:
            try:
                resume_text = file_bytes.decode("utf-8")
            except UnicodeDecodeError:
                resume_text = file_bytes.decode("latin-1")

        # Preview resume
        with st.expander("📄 Preview Resume Text"):
            st.write(resume_text[:3000])

        # Clean text
        cleaned_resume = cleanResume(resume_text)

        # Vectorize
        input_features = tfidf.transform([cleaned_resume])

        # Predict
        prediction_id = int(clf.predict(input_features)[0])

        # Confidence (if model supports it)
        confidence = None
        if hasattr(clf, "decision_function"):
            scores = clf.decision_function(input_features)
            confidence = round(max(scores[0]) * 100, 2)

        # Get label
        category_name = category_mapping.get(prediction_id, "Unknown")

    # Display results in modern card
    st.success("✅ Analysis Complete!")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("📌 Predicted Category", category_name)

    with col2:
        st.metric("🧠 Prediction ID", prediction_id)

    if confidence:
        st.metric("📊 Confidence Score", f"{confidence}%")

    st.write("---")

    st.info("💡 Tip: Better formatted resumes give more accurate predictions")

