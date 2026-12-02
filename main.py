


import os
import tempfile
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")

load_dotenv()
API_KEY = os.environ.get("GOOGLE_API_KEY")
if not API_KEY:
    st.error("GOOGLE_API_KEY is not set. Add it to a .env file next to app.py.")
    st.stop()

PROMPT = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant answering questions about the following document.

Use ONLY the information in the context to answer.
If the answer is not in the context, say: "I couldn't find this information in the document."

Context:
{context}

Question:
{question}
"""
)


@st.cache_resource
def load_models():
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", api_key=API_KEY)
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash-lite", temperature=0.2, api_key=API_KEY)
    return embeddings, PROMPT | llm | StrOutputParser()


embeddings, chain = load_models()


def format_docs(docs):
    return "\n\n".join(f"[Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}" for d in docs)


def index_pdf(file_bytes: bytes):
    """Load, split and embed the PDF. Returns (retriever, page_count)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        path = tmp.name
    try:
        docs = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    if not any(d.page_content.strip() for d in docs):
        raise ValueError("No text found. This looks like a scanned PDF, which needs OCR.")

    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    store = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name=f"pdf_{uuid.uuid4().hex}",
    )
    return store.as_retriever(search_kwargs={"k": 4}), len(docs)


# ---------- Sidebar: upload ----------
with st.sidebar:
    st.header("Your PDF")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded:
        file_id = (uploaded.name, uploaded.size)
        if st.session_state.get("file_id") != file_id:  # new file -> (re)index
            with st.spinner("Reading and indexing your PDF…"):
                try:
                    retriever, pages = index_pdf(uploaded.getvalue())
                except ValueError as e:
                    st.error(str(e))
                    st.stop()
            st.session_state.update(
                file_id=file_id, retriever=retriever, pages=pages, messages=[]
            )
        st.caption(f"{uploaded.name} · {st.session_state.pages} pages")

        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()
    else:
        # file removed -> drop old state
        for key in ("file_id", "retriever", "pages", "messages"):
            st.session_state.pop(key, None)

# ---------- Main: chat ----------
st.title("Chat with your PDF")

if "retriever" not in st.session_state:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("pages"):
            st.caption(f"From page(s) {', '.join(map(str, msg['pages']))}")

if question := st.chat_input("Ask about this PDF"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        docs = st.session_state.retriever.invoke(question)
        answer = st.write_stream(
            chain.stream({"context": format_docs(docs), "question": question})
        )
        pages = sorted({d.metadata.get("page", 0) + 1 for d in docs})
        st.caption(f"From page(s) {', '.join(map(str, pages))}")

    st.session_state.messages.append({"role": "assistant", "content": answer, "pages": pages})