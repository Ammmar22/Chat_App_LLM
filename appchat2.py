import streamlit as st
import ollama
from sentence_transformers import SentenceTransformer, util
import fitz # PyMuPDF
import numpy as np

# --- 1. SETUP UI ---
st.set_page_config(page_title="My Private AI", layout="wide")
st.title("📄 Local PDF Chat (Strict Grounding Mode)")

# Load the brain (cached)
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# --- 2. SIDEBAR: PDF UPLOAD ---
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")
    
    # Sensitivity Slider: Adjust how strict the search is
    threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.35, 0.05)
    
    if uploaded_file:
        with st.spinner("Analyzing PDF..."):
            doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            # Store chunks with metadata (page numbers)
            text_chunks = [{"text": page.get_text(), "page": i+1} for i, page in enumerate(doc)]
            raw_texts = [item["text"] for item in text_chunks]
            embeddings = model.encode(raw_texts)
            st.success("PDF Ready!")

# --- 3. CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about the PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # SEARCH MEMORY (RAG)
    query_vec = model.encode(prompt)
    scores = util.cos_sim(query_vec, embeddings)[0]
    best_idx = np.argmax(scores)
    confidence_score = scores[best_idx].item()

    with st.chat_message("assistant"):
        # GUARDRAIL 1: CHECK CONFIDENCE
        if confidence_score < threshold:
            answer = f"⚠️ **Low Confidence ({confidence_score:.2f}):** This information is not mentioned in the document."
            st.warning(answer)
        else:
            context = text_chunks[best_idx]["text"]
            page_num = text_chunks[best_idx]["page"]
            
            # GUARDRAIL 2: STRICT SYSTEM PROMPT
            full_prompt = f"""
            SYSTEM: You are a strict assistant. Answer ONLY using the context provided below. 
            If the context does not contain the answer, say "I am sorry, but I cannot find that in the document."
            DO NOT use your own external knowledge.
            
            CONTEXT: {context}
            
            USER QUESTION: {prompt}
            """
            
            response = ollama.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': full_prompt}])
            answer = response['message']['content']
            
            # GUARDRAIL 3: ADD SOURCE CITATION
            answer += f"\n\n*(Source: Page {page_num}, Confidence: {confidence_score:.2f})*"
            st.markdown(answer)
        
        st.session_state.messages.append({"role": "assistant", "content": answer})