import streamlit as st
from dotenv import load_dotenv
import os
import requests

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- PAGE SETUP ---
st.set_page_config(page_title="Resume RAG Chatbot", layout="wide")
st.title("📄 Resume Job Match Chatbot (RAG)")

# --- CUSTOM FUNCTION TO TALK TO GROQ API ---
# Using the NEW model name: llama-3.1-8b-instant
def query_groq_api(prompt):
    API_URL = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "llama-3.1-8b-instant", # <--- THE FIX IS HERE
        "messages": [
            {"role": "system", "content": "You are a helpful AI career assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.5,
        "max_tokens": 512
    }
    
    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error communicating with AI: {e}"

# --- MAIN APP LOGIC ---

uploaded_file = st.file_uploader("Upload your Resume (PDF)", type="pdf")

if uploaded_file:
    with open("resume.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("Resume uploaded successfully!")

    # Load PDF
    loader = PyPDFLoader("resume.pdf")
    documents = loader.load()

    # Split text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Ask question
    query = st.text_input("Ask job-related questions 👇")

    if query:
        with st.spinner("Thinking..."):
            # 1️⃣ Retrieve relevant documents (Local)
            docs = retriever.invoke(query)
            context = "\n\n".join([doc.page_content for doc in docs])

            # 2️⃣ Build prompt
            prompt = f"""
You are an AI career assistant.

Resume Content:
{context}

Question:
{query}

Give a clear, professional answer based ONLY on the resume.
"""

            # 3️⃣ Get answer from Groq API
            answer = query_groq_api(prompt)

        st.subheader("🤖 Answer")
        st.write(answer)

else:
    st.info("Please upload a resume PDF to start.")