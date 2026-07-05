# YouTube RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about any YouTube video using its transcript. Simply provide a YouTube video ID, and the application retrieves the transcript, builds a FAISS vector store, and uses a local LLM through Ollama to generate context-aware responses.

## Features

- Query any YouTube video using its video ID
- Automatic transcript extraction
- Semantic search with FAISS vector database
- Local inference using Ollama (Llama 3.2)
- Interactive chat interface built with Streamlit
- Persistent vector-store caching for faster repeated queries
- No external LLM APIs required

## Tech Stack

- **Frontend:** Streamlit
- **LLM:** Ollama (Llama 3.2)
- **Framework:** LangChain
- **Embeddings:** Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Database:** FAISS
- **Transcript Loader:** YouTube Transcript API

## Project Structure

```text
youtube-rag-chatbot/
│
├── app.py                 # Streamlit application
├── ytchatbot.py           # RAG pipeline
├── cache/                 # Cached FAISS indexes
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/youtube-rag-chatbot.git
cd youtube-rag-chatbot
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Ollama

Download and install Ollama from:

https://ollama.com/download

### 4. Download the model

```bash
ollama pull llama3.2
```

### 5. Start the Ollama server

```bash
ollama serve
```

### 6. Launch the application

```bash
streamlit run app.py
```

## Usage

1. Enter a YouTube video ID.
2. Wait for the transcript to be processed.
3. Ask questions about the video's content.
4. Continue the conversation with follow-up questions.

## How It Works

```text
YouTube Video
      │
      ▼
Transcript Extraction
      │
      ▼
Text Chunking
      │
      ▼
Hugging Face Embeddings
      │
      ▼
FAISS Vector Store
      │
      ▼
Retriever
      │
      ▼
Ollama (Llama 3.2)
      │
      ▼
Generated Response
```

## Performance Optimizations

To reduce processing time for repeated queries, the application implements persistent FAISS vector-store caching.

When a video is processed for the first time:

- The transcript is downloaded.
- The transcript is split into chunks.
- Embeddings are generated.
- A FAISS index is created and stored locally.

For subsequent sessions, the cached vector store is loaded directly from disk, eliminating the need to regenerate embeddings.

## Requirements

- Python 3.10+
- Ollama
- Llama 3.2 model
- Internet connection for transcript retrieval

## Future Improvements

- Conversation memory
- Timestamped source citations
- Multi-video querying
- Support for PDF and document uploads
- Hybrid search (BM25 + vector retrieval)
- Streaming LLM responses
- Docker deployment
