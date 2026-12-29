import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


## loading the llm
llm = ChatOllama(model = "qwen2.5:1.5b",temperature=0)

#create embedding model
embedding_model = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

#create prmpt
prompt = ChatPromptTemplate.from_template("""
Answer using only the provided context.

If the answer is unavailable, say you don't know.

Context:
{context}

Question:
{question}

""")

uploaded_file = st.file_uploader("Upload your PDF",type="pdf")

if uploaded_file is not None:
    with open("uploaded.pdf","wb") as file:
        file.write(uploaded_file.getbuffer())
    loader  = PyPDFLoader("uploaded.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model)
    st.success("Document embeddings stored successfully!")
    st.success("PDF uploaded and processed successfully!")
    st.write("Total pages: ",len(documents))
    st.write("Total chunks: ",len(chunks))
    st.subheader("Ask questions about your PDF")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    question = st.chat_input("Ask something about your PDF...")
    if question:
        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })
        with st.chat_message("user"):
            st.write(question)
        # Retrieve relevant chunks
        results = vectorstore.similarity_search(
            question,
            k=3
        )
        # Combine retrieved text
        context = "\n\n".join(
            doc.page_content for doc in results
        )
        # Generate answer
        formatted_prompt = prompt.invoke({
            "context": context,
            "question": question
        })
        response = llm.invoke(formatted_prompt)
        answer = response.content
        # Display assistant response
        with st.chat_message("assistant"):
            st.write(answer)
            st.write("**Sources:**")
            source_pages = sorted({
                doc.metadata.get("page") + 1
                for doc in results
            })
            for page in source_pages:
                st.write(f"Page {page}")
        # Save assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })