import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
import nltk
import os
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from gensim.models import Word2Vec

# --- UI Configuration ---
st.set_page_config(page_title="IT Ticket Classifier", page_icon="🎫", layout="centered")

# --- NLTK Downloads (Streamlit safe) ---
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    
download_nltk_data()

# --- Load Models (Streamlit safe) ---
@st.cache_resource
def load_models():
    # Paths relative to the project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    tfidf_vectorizer = joblib.load(os.path.join(base_dir, 'src', 'tfidf_vectorizer.pkl'))
    tfidf_model = joblib.load(os.path.join(base_dir, 'models', 'tfidf_baseline_model.pkl'))
    
    w2v_embeddings = Word2Vec.load(os.path.join(base_dir, 'models', 'word2vec_embeddings.model'))
    w2v_model = joblib.load(os.path.join(base_dir, 'models', 'word2vec_model.pkl'))
    
    return tfidf_vectorizer, tfidf_model, w2v_embeddings, w2v_model

try:
    tfidf_vectorizer, tfidf_model, w2v_embeddings, w2v_model = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"Error loading models. Make sure you have trained and saved them properly. Details: {e}")
    models_loaded = False

# --- Preprocessing Logic ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())
    tokens = nltk.word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(cleaned_tokens)

def get_sentence_vector(sentence_tokens, word2vec_model):
    vector_size = word2vec_model.vector_size
    valid_words = [word for word in sentence_tokens if word in word2vec_model.wv]
    if len(valid_words) == 0:
        return np.zeros(vector_size)
    word_vectors = [word2vec_model.wv[word] for word in valid_words]
    return np.mean(word_vectors, axis=0)

# --- Streamlit UI ---

st.title("🎫 IT Support Ticket Classifier")
st.markdown("""
Welcome to the automated IT support ticket classifier. 
Enter a problem description below, and we will classify it using two different NLP models: **TF-IDF** and **Word2Vec**.
""")

user_input = st.text_area("Enter ticket description here:", placeholder="E.g., I cannot access my email account...")

if st.button("Classify Ticket"):
    if not user_input.strip():
        st.warning("Please enter a ticket description before classifying.")
    elif not models_loaded:
        st.error("Cannot classify because models failed to load.")
    else:
        with st.spinner("Analyzing text..."):
            # 1. Preprocess the text
            cleaned_text = preprocess_text(user_input)
            
            if not cleaned_text.strip():
                st.warning("After preprocessing, the text is empty. Please provide a more descriptive text.")
            else:
                # 2. Predict using TF-IDF Pipeline
                tfidf_features = tfidf_vectorizer.transform([cleaned_text])
                tfidf_prediction = tfidf_model.predict(tfidf_features)[0]
                
                # 3. Predict using Word2Vec Pipeline
                tokens = cleaned_text.split()
                w2v_features = get_sentence_vector(tokens, w2v_embeddings).reshape(1, -1)
                w2v_prediction = w2v_model.predict(w2v_features)[0]
                
                # 4. Display Results
                st.success("Analysis Complete!")
                st.markdown("### Classification Results:")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.info("📊 **TF-IDF Model**")
                    st.write(f"**Predicted Category:**")
                    st.markdown(f"<h4 style='color: #2e86c1;'>{tfidf_prediction}</h4>", unsafe_allow_html=True)
                    
                with col2:
                    st.success("🧠 **Word2Vec Model**")
                    st.write(f"**Predicted Category:**")
                    st.markdown(f"<h4 style='color: #27ae60;'>{w2v_prediction}</h4>", unsafe_allow_html=True)
                    
                with st.expander("Show Preprocessed Text Details"):
                    st.write(f"**Original Text:** {user_input}")
                    st.write(f"**Preprocessed Text:** {cleaned_text}")
