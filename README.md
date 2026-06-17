# ResearchQuest

ResearchQuest is a RAG application that combines semantic document retrieval with an active-recall quiz engine. Using Sentence Transformers, FAISS vector search, and Llama 3.1 via Groq, it delivers grounded answers from uploaded PDFs and reinforces learning through an interactive concept based game.

The project combines semantic search, vector retrieval, and large language models to provide grounded answers from uploaded PDF documents while encouraging active recall through a quiz-based learning experience.

## Demo

Live Demo: https://researchquest.streamlit.app/

### Chat Interface

![Chat Interface](images/chatinterface.png)

### Concept Quest

![Concept Quest](images/conceptquestinterface.png)

### Question Answering

![Question Answering](images/queryinterface.png)

### Document Summary

![Document Summary](images/docsummary.png)




---

## Features

### PDF Chat (RAG)

* Upload research papers or PDF documents
* Extract and process document text
* Generate embeddings using Sentence Transformers
* Store vectors in a FAISS index for semantic retrieval
* Ask questions in natural language
* Generate answers grounded in retrieved document context
* Display source page citations

### Concept Quest

* Automatically extract important concepts from the document
* Generate concept hints using an LLM
* Quiz users on key ideas from the paper
* Track correct and incorrect answers
* Reinforce learning through active recall

---

## Architecture

```text
PDF Upload
    ↓
Text Extraction (PyPDF)
    ↓
Semantic Chunking
    ↓
SentenceTransformer Embeddings
    ↓
FAISS Vector Index
    ↓
User Query
    ↓
Query Embedding
    ↓
Similarity Search
    ↓
Relevant Chunks Retrieved
    ↓
Llama 3.1 (Groq)
    ↓
Grounded Response + Citations
```


---

## How It Works

### Document Processing

1. PDF text is extracted page by page using PyPDF.
2. Text is split into sentence-aware chunks (120 words max) with overlap to preserve context across chunk boundaries.
3. Embeddings are generated for each chunk using Sentence Transformers.
4. Embeddings are indexed with FAISS for efficient similarity search.

### Question Answering

1. The user submits a question.
2. The question is converted into an embedding.
3. FAISS retrieves the most relevant document chunks.
4. Retrieved chunks are inserted into the prompt as context.
5. Llama 3.1 generates a response based only on the retrieved content.
6. Source page references are displayed alongside the answer.

### Concept Extraction

After document processing, a subset of the document is analyzed to identify key concepts. These concepts are then used to generate hints and power the Concept Quest game mode.

---

## Key Design Decisions

### Semantic Chunking with Overlap

Instead of splitting documents into fixed-size blocks, the application chunks text at sentence boundaries and retains overlap between chunks. This helps preserve context during retrieval and improves answer quality.

### FAISS for Retrieval

Embeddings are indexed using FAISS to enable efficient similarity search across document chunks. This allows relevant context to be retrieved quickly even as document size increases.

### Grounded Responses

Retrieved chunks are injected into the prompt and the model is instructed to answer only from the provided context. This reduces hallucinations and keeps responses tied to the uploaded document.

### Active Recall Learning

Most PDF chat applications stop at question answering. ResearchQuest extends the learning process by extracting concepts from the document and turning them into an interactive quiz experience.

---

## Tech Stack

* Python
* Streamlit
* Groq API
* Llama 3.1 8B Instant
* Sentence Transformers
* FAISS
* PyPDF
* NumPy
* python-dotenv

---

## Project Structure

```text
ResearchQuest/
│
├── app.py              # Main Streamlit application
├── game.py             # Concept extraction and game logic
├── requirements.txt
├── .env
└── README.md
```


---

## Installation

Clone the repository:

```bash
git clone <https://github.com/mehreenzafarr/ResearchQuest>
cd ResearchQuest
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key
```

Run the application:

```bash
streamlit run app.py
```

---

## Challenges & Solutions

1. Chunking strategy

Fixed size chunking often split concepts across chunks, reducing retrieval quality. Switching to sentence-aware chunking with overlap preserved context and produced more coherent answers.

2. Summarization vs Retrieval

Top k retrieval works well for targeted questions but performs poorly for document wide summaries. To address this, summary requests use evenly sampled chunks from across the document instead of retrieval alone.

3. Reliable concept extraction

LLM outputs can be inconsistent to parse. Using a structured concept-and-hint format made extraction more predictable and simplified downstream processing.

---

## Future Improvements

* Hybrid retrieval (BM25 + vector search)
* Multi-document support
* Cross-document querying
* Retrieval evaluation metrics
* Reranking pipelines for improved retrieval accuracy

---

## Why I Built This

Most PDF chatbots focus solely on answering questions. I wanted to explore whether retrieval-based systems could also support learning and knowledge retention.

ResearchQuest combines a traditional RAG pipeline with an active recall game mode that encourages users to engage with concepts from a document rather than simply consume information. The goal was to build a tool that not only helps users find information but also helps them understand and remember it.
