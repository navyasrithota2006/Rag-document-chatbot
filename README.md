# PDF Question Answering System using RAG

A PDF-based Question Answering application built using **Retrieval-Augmented Generation (RAG)**. Users can upload PDF documents and ask questions. The application retrieves relevant information from the document and generates context-based answers using a locally running Large Language Model (LLM).

## Features

- Upload PDF documents.
- Extract text from PDFs using PyPDFLoader.
- Split documents into smaller chunks.
- Generate semantic embeddings using Hugging Face.
- Store and retrieve vectors using ChromaDB.
- Generate answers using Qwen 2.5 (1.5B).
- Run the LLM locally using Ollama.
- Display source page references.
- Interactive chat interface using Streamlit.

## Tech Stack

- Python
- LangChain
- PyPDFLoader
- Hugging Face Embeddings
- all-MiniLM-L6-v2
- ChromaDB
- Ollama
- Qwen 2.5 (1.5B)
- Streamlit

## Screenshots

### Application Interface

![Application Interface](screenshots/app-interface.png)

### Question Answering

![Question Answering](screenshots/question-answer1.png)

### Answer with Source References

![Answer with Source References](screenshots/question-answer2.png)

## How It Works

1. **Document Loading:** Extracts text from uploaded PDF documents.
2. **Text Splitting:** Divides extracted text into smaller chunks using RecursiveCharacterTextSplitter.
3. **Embedding Generation:** Converts text chunks into numerical vector representations.
4. **Vector Storage:** Stores embeddings in ChromaDB.
5. **Retrieval:** Finds relevant document chunks based on the user's question.
6. **Answer Generation:** Passes the retrieved context to Qwen 2.5 to generate an answer.
7. **Source References:** Displays the page numbers of retrieved content.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/navyasrithota2006/Rag-document-chatbot
cd rag-document-chatbot
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Install Ollama

Download Ollama from https://ollama.com/

Pull the model:

```bash
ollama pull qwen2.5:1.5b
```

### 4. Run the application

```bash
uv run streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Support multiple PDF documents.
- Improve retrieval quality.
- Add conversational memory.
- Improve document processing and error handling.

## Author

Developed as a hands-on project to learn and implement Retrieval-Augmented Generation using open-source tools and locally running language models.