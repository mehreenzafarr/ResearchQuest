# ResearchQuest
# RAG-based Streamlit app for chatting with PDFs + concept learning game
import re
import os
import time
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from game import extract_concepts
from game import select_random_concept
from game import check_guess
from game import generate_hint
 



load_dotenv()
 
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
 
st.set_page_config(page_title="ResearchQuest", layout="wide")
 

# UI styling

st.markdown("""
<style>
 
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
body::before, body::after {
    content: '';
    position: fixed;
    border-radius: 50%;
    filter: blur(100px);
    opacity: 0.35;
    z-index: 0;
    pointer-events: none;
}

body::before {
    width: 600px;
    height: 600px;
    background: #06B6D4;
    top: -150px;
    left: -150px;
}

body::after {
    width: 500px;
    height: 500px;
    background: #7C3AED;
    bottom: -100px;
    right: -100px;
}
 
/* GLOBAL FONT */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
 
/* CHAT INPUT WRAPPER */
[data-testid="stChatInput"],
[data-testid="stChatInputContainer"],
[data-testid="stBottomBlockContainer"],
.stChatInputContainer {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
 
/* USER MESSAGE */
.user-msg {
    background-color: #06B6D4;
    color: #0a0f12;
    padding: 12px 16px;
    border-radius: 12px;
    margin: 8px 0;
    width: fit-content;
    max-width: 70%;
    margin-left: auto;
    font-size: 0.95rem;
    line-height: 1.5;
}
 
/* ASSISTANT MESSAGE */
.assistant-msg {
    background-color: #1E3A4A;
    color: #F1F5F9;
    padding: 12px 16px;
    border-radius: 12px;
    margin: 8px 0;
    width: fit-content;
    max-width: 70%;
    margin-right: auto;
    font-size: 0.95rem;
    line-height: 1.5;
}
 
/* SIDEBAR TITLE */
.sidebar-title {
    font-size: 1.3rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: #06B6D4;
    margin-bottom: 0.5rem;
}
 
/* HINT CARD */
.hint-card {
    background-color: #1E2A2E;
    border-left: 4px solid #06B6D4;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 16px 0;
    font-size: 1rem;
    color: #F1F5F9;
    line-height: 1.6;
}
 
/* SCORE CARD */
.score-card {
    background-color: #1E1E1E;
    border-radius: 8px;
    padding: 10px 16px;
    text-align: center;
    font-weight: 600;
    color: #06B6D4;
}
 
/* TAB STYLING */
[data-testid="stTab"] {
    font-size: 0.95rem;
    font-weight: 500;
}
 
/* REMOVE DEFAULT DIV BACKGROUNDS */
div {
    border-color: transparent !important;
}
 
</style>
""", unsafe_allow_html=True)
 
# Sidebar controls
with st.sidebar:
    st.markdown("<div class='sidebar-title'>ResearchQuest</div>", unsafe_allow_html=True)
    st.caption("Upload a research paper and start learning.")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    st.divider()
    st.caption("Mehreen Zafar · NLP & RAG Systems")
#checks if PDF is uploaded or not
if uploaded_file and (
    "current_file" not in st.session_state
    or st.session_state.current_file != uploaded_file.name
):
    st.session_state.current_file = uploaded_file.name
    st.session_state.vector_ready = False
    st.session_state.concepts = []
    st.session_state.current_concept = None
 
#Tabs
tab1, tab2 = st.tabs(["Chat", "Concept Quest"])
 
#Session State
if "vector_ready" not in st.session_state:
    st.session_state.vector_ready = False
 
if "messages" not in st.session_state:
    st.session_state.messages = []
 
if "index" not in st.session_state:
    st.session_state.index = None
 
if "chunks" not in st.session_state:
    st.session_state.chunks = []
 
if "game_mode" not in st.session_state:
    st.session_state.game_mode = False
 
if "concepts" not in st.session_state:
    st.session_state.concepts = []
 
if "current_concept" not in st.session_state:
    st.session_state.current_concept = None
 
if "score" not in st.session_state:
    st.session_state.score = {"correct": 0, "wrong": 0}
 
if "feedback" not in st.session_state:
    st.session_state.feedback = None
 
# split PDF text into overlapping chunks for better retrieval quality
def chunk_text(pdf_pages, max_words=120, overlap=30): # max_words controls chunk size and overlap keeps continuity between chunks
    chunks = []
    chunk_id = 0
 
    for page_num, page_text in enumerate(pdf_pages, start=1):
        sentences = re.split(r'(?<=[.!?])\s+', page_text)# split into sentences to avoid breaking chunks mid sentence
        current_chunk = []
        current_length = 0
 
        for sentence in sentences:
            words = sentence.split()
            # start a new chunk when word limit is exceeded
            if current_length + len(words) > max_words:
                if current_chunk:
                    chunks.append({
                        "text": " ".join(current_chunk),
                        "page": page_num,
                        "chunk_id": chunk_id
                    })
                    chunk_id += 1
                    current_chunk = current_chunk[-overlap:]
                    current_length = sum(len(s.split()) for s in current_chunk)
 
            current_chunk.append(sentence)
            # recalculate chunk size after applying overlap
            current_length += len(words)

            # flush remaining sentences at end of page

        if current_chunk:
            chunks.append({
                "text": " ".join(current_chunk),
                "page": page_num,
                "chunk_id": chunk_id
            })
            chunk_id += 1
 
    return chunks
 
#creating embeddings for each chunk using sentence transformer model
def create_embeddings(chunks):
    texts = [c["text"] for c in chunks]
    return np.array(embedding_model.encode(texts))
 
# building FAISS index for efficient similarity search
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index
 
# extract key concepts from the document using LLM and return list of concepts + hints for the game
def search(query, index, chunks, k=5):
    q_emb = embedding_model.encode([query])
    _, indices = index.search(np.array(q_emb), k) #searhch the index for top k relevant chunks based on query embedding and return those chunks for llm context
    return [chunks[i] for i in indices[0]]
 
#streaming response 
def stream_response(text):
    placeholder = st.empty()
    output = ""
    for char in text:
        output += char
        time.sleep(0.01) #for streaming effect 
        placeholder.markdown(output)
    return output
 
#pdf processing logic 
chunks = []
text = ""
 
if uploaded_file: #check if a new file is uploaded or not to avoid reprocessing 
    with st.spinner("Reading your PDF..."):
        reader = PdfReader(uploaded_file)
        pdf_pages = []
 
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pdf_pages.append(page_text)
 
        text = "\n".join(pdf_pages) #combine all pages for concept extraction and chunking
        chunks = chunk_text(pdf_pages)
 
        if not st.session_state.vector_ready: #only create embeddings and index if not already done for current file to save time on re-uploads
            embeddings = create_embeddings(chunks)
            st.session_state.index = build_faiss_index(embeddings)
            st.session_state.chunks = chunks
            st.session_state.vector_ready = True
 
        #Concept Extraction logic for game
        if not st.session_state.concepts:
            sample_text = text[:4000] #use first 4000 chars for concept extraction to stay within token limits
            st.session_state.concepts = extract_concepts(client, sample_text)
            st.session_state.current_concept = select_random_concept(st.session_state.concepts)
 
        st.success("Document ready — you can start asking questions!")
 
#Tab 1 (Chat with PDF)
with tab1:
    st.markdown("""
    <h1 style='text-align: center;
               background: linear-gradient(90deg, #06B6D4, #7C3AED);
               -webkit-background-clip: text;
               -webkit-text-fill-color: transparent;
               font-size: 3rem;
               font-weight: 700;'>
        Chat with your PDF
    </h1>
""", unsafe_allow_html=True)
 
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='assistant-msg'>{msg['content']}</div>", unsafe_allow_html=True)
 
    query = st.chat_input("Ask a question about your PDF...")
 
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        st.markdown(f"<div class='user-msg'>{query}</div>", unsafe_allow_html=True)
 
        summary_keywords = ["summarize", "summary", "overview", "what is this document about"]
        status = st.empty()
        status.markdown("Processing your request...")
 
        if any(word in query.lower() for word in summary_keywords):
            status.markdown("Creating document summary...")
            chunks = st.session_state.chunks
            MAX_CHUNKS = 8 #safety net to avoid sending too much context to LLM for long documents - we can sample chunks evenly across the document to get a representative summary without hitting token limits
            step = max(1, len(chunks) // MAX_CHUNKS)
            sampled_chunks = chunks[::step]
            context = "\n\n".join([c["text"] for c in sampled_chunks]) #combine sampled chunks for summary context
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant", 
                messages=[{"role": "user", "content": f"Summarize this document in a clear structured way:\n\n{context}"}]
            )
            answer = response.choices[0].message.content
            citations = "" #summary doesnot need citations
 
        else:
            if st.session_state.index is None:
                st.error("Please upload a PDF first.")
                st.stop()

            chunks = st.session_state.chunks
            status.markdown("Searching document...")
            #Retrival stage of the RAG pipeline
            relevant_chunks = search(query, st.session_state.index, chunks)
            status.markdown("Reading relevant sections...")
            context = "\n\n".join([c["text"] for c in relevant_chunks])
            #Generating answer using LLM with retrieved chunks as context
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": f"Answer ONLY using the context below:\n\n{context}\n\nQuestion: {query}"}]
            )
            answer = response.choices[0].message.content
            pages = sorted(set(c["page"] for c in relevant_chunks))
            citations = "Sources: " + ", ".join([f"Page {p}" for p in pages])

        #combining final response with citations if available 
        final_answer = answer + ("\n\n" + citations if citations else "")
        status.empty()
        st.session_state.messages.append({"role": "assistant", "content": final_answer})
        st.markdown(f"<div class='assistant-msg'>{final_answer}</div>", unsafe_allow_html=True)
 
#Tab 2 (Concept Quest Game)
with tab2:
    st.markdown("""
    <h1 style='text-align: center;
               background: linear-gradient(90deg, #06B6D4, #7C3AED);
               -webkit-background-clip: text;
               -webkit-text-fill-color: transparent;
               font-size: 3rem;
               font-weight: 700;'>
        Concept Quest
    </h1>
""", unsafe_allow_html=True)
    st.caption("Test your understanding of key concepts from the document.")
 
    if not st.session_state.vector_ready:
        st.info("Upload a PDF first to play.")
    elif not st.session_state.concepts:
        st.warning("No concepts extracted yet.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"<div class='score-card'>Correct &nbsp; {st.session_state.score['correct']}</div>", unsafe_allow_html=True)
        with col2:
            st.markdown(f"<div class='score-card'>Wrong &nbsp; {st.session_state.score['wrong']}</div>", unsafe_allow_html=True)
 
        st.divider()

        #for random concept selection and game logic
        concept = st.session_state.current_concept 
 
        if concept:
            if st.session_state.feedback:
                kind, msg = st.session_state.feedback
                if kind == "correct":
                    st.success(msg)
                else:
                    st.error(msg)
                st.session_state.feedback = None
 
            st.markdown(f"<div class='hint-card'><strong>Hint</strong><br>{concept['hint']}</div>", unsafe_allow_html=True)
 
            guess = st.text_input("Your answer:", key="game_input", placeholder="Type the concept name...")
 
            btn1, btn2 = st.columns([1, 1])
 
            with btn1:
                if st.button("Submit", use_container_width=True):
                    if guess.strip():
                        if check_guess(guess, concept['concept']):
                            st.session_state.feedback = ("correct", f"Correct! The answer was: {concept['concept']}")
                            st.session_state.score["correct"] += 1
                        else:
                            st.session_state.feedback = ("wrong", f"Incorrect. The answer was: {concept['concept']}")
                            st.session_state.score["wrong"] += 1
                        st.session_state.current_concept = select_random_concept(st.session_state.concepts)
                        st.rerun()
                    else:
                        st.warning("Please enter an answer first.")
 
            with btn2:
                if st.button("Skip", use_container_width=True):
                    st.session_state.current_concept = select_random_concept(st.session_state.concepts)
                    st.rerun() #refreshes the game with a new concept when user skips