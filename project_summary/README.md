# RAG Chatbot Project Summary

## What it does

A RAG (Retrieval-Augmented Generation) chatbot for querying course materials. Users can ask questions about courses, and the chatbot retrieves relevant information from course documents and generates answers using a local LLM.

## Architecture

### Backend (`backend/`)

Python FastAPI with several components:
- **RAGSystem** — orchestrates document ingestion and query processing
- **AIGenerator** — wraps Ollama API with tool-use (the LLM decides when to search)
- **VectorStore** — ChromaDB for storing course content embeddings
- **DocumentProcessor** — parses course text files into chunks
- **search_tools.py** — Tool ABC and ToolManager registry
- **session_manager.py** — in-memory conversation history per session
- **config.py** — dataclass-based config loading from `.env`
- **models.py** — Pydantic models: Course, Lesson, CourseChunk

### Frontend (`frontend/`)

Simple vanilla HTML/CSS/JS chat UI served by FastAPI's StaticFiles.

### Data (`docs/`)

Course documents in `.txt` format with expected header format:
```
Course Title: ...
Course Link: ...
Course Instructor: ...

Lesson 0: Title
Lesson Link: ...
Content...
```

## How it works

1. Documents are loaded and chunked at startup, stored in ChromaDB with embeddings
2. User sends a query via the chat UI
3. Ollama (local LLM) decides whether to search course content using the `CourseSearchTool`
4. If needed, it searches the vector store for relevant chunks
5. The LLM generates a final answer based on the retrieved context

## Running it

```bash
# Install deps and run
uv sync
./run.sh
```

- App available at http://localhost:8000
- API docs at http://localhost:8000/docs

## API Endpoints

- `POST /api/query` — Takes `{query, session_id?}`, returns `{answer, sources[], session_id}`
- `GET /api/courses` — Returns `{total_courses, course_titles[]}`

## Environment

- Requires Ollama running locally
- Key settings in `.env`: chunk size (800), overlap (100), max results (5), max history (2)
- ChromaDB persists to `backend/chroma_db/`
- Uses `sentence-transformers/all-MiniLM-L6-v2` for embeddings
