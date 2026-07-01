import streamlit as st
import os
import tempfile
import uuid
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

st.set_page_config(page_title="Paper2Simple", page_icon="📚")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&family=Merriweather:wght@400;700&display=swap');

.stApp {
    background-color: #FFF5F9;
    background-image:
        radial-gradient(at 15% 20%, #FFC2D1 0px, transparent 50%),
        radial-gradient(at 85% 30%, #C77DFF 0px, transparent 55%),
        radial-gradient(at 50% 85%, #FF8FAB 0px, transparent 50%);
    color: #1A1A1A;
    font-family: 'Segoe UI', Arial, sans-serif;
}

.stApp::before {
    content: "📚 ✏️ 🖊️ 💡 🧠 📝 📖 🎓";
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    font-size: 60px;
    line-height: 220px;
    letter-spacing: 140px;
    opacity: 0.12;
    pointer-events: none;
    z-index: 0;
    white-space: pre-wrap;
    word-break: break-all;
    overflow: hidden;
}

h1 {
    font-family: Georgia, 'Times New Roman', serif;
    font-weight: 700;
    background: linear-gradient(90deg, #4a90d9, #e88fa0, #f5a05a);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

h2, h3 {
    font-family: Georgia, 'Tims New Roman', serif;
    color: #1A1A1A;
}

[data-testid="stTextInput"] input, [data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF !important;
    color: #1A1A1A !important;
    border-radius: 16px !important;
    border: 1px solid #F0E6F5 !important;
    box-shadow: 0 8px 32px rgba(157, 78, 221, 0.08);
}

[data-testid="stHeaderActionElements"] {
    border: 2px dashed #C77DFF !important;
}

.stButton>button {
    background: linear-gradient(90deg, #C77DFF, #FF8FAB);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 8px 20px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.08);
}
</style>
""", unsafe_allow_html=True)

st.title("📚 Paper2Simple: AI Study Buddy")
st.caption("Upload any PDF • Get accurate answers with page numbers")

# API Key
api_key = st.text_input("Enter your Nvidia API Key:", type="password", placeholder="nvapi-...")

if not api_key:
    st.warning("Please enter your Nvidia API key to continue.")
    st.stop()

os.environ["NVIDIA_API_KEY"] = api_key

# Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None


@st.cache_resource(show_spinner=False)
def get_embeddings(nvidia_api_key):
    return NVIDIAEmbeddings(model="nvidia/nv-embed-v1", nvidia_api_key=nvidia_api_key)


def process_pdf(uploaded_file):
    if (st.session_state.current_pdf == uploaded_file.name and
            st.session_state.vectorstore is not None):
        return st.session_state.vectorstore

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)

        embeddings = get_embeddings(api_key)

        if st.session_state.vectorstore:
            try:
                st.session_state.vectorstore.delete_collection()
            except Exception:
                pass

        vectorstore = Chroma(
            collection_name=f"pdf_{uuid.uuid4().hex[:8]}",
            embedding_function=embeddings
        )

        batch_size = 20
        total = len(chunks)
        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            vectorstore.add_documents(batch)

        return vectorstore

    finally:
        os.unlink(tmp_path)


def create_qa_chain(vectorstore):
    llm = ChatNVIDIA(
        model="meta/llama-3.1-8b-instruct",
        temperature=0.1,
        max_tokens=1024
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    prompt_template = """You are a helpful study assistant. Use the context below from the uploaded PDF as the primary source to answer the question accurately.

After answering from the context, you may also add your own additional explanation, real-world examples, or analogies beyond the PDF to help the student understand the concept better - clearly label this extra part as "Beyond the PDF" so the student knows what came from their document versus general knowledge.

If the context doesn't contain the answer at all, say so, but still try to explain the concept generally if you can.

Context:
{context}

Question: {question}
Answer:"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )


# Main App
uploaded_file = st.file_uploader("Upload your PDF textbook/notes", type=["pdf"])

if uploaded_file:
    with st.spinner("Processing PDF... This may take a while depending on size."):
        try:
            vectorstore = process_pdf(uploaded_file)

            st.session_state.vectorstore = vectorstore
            st.session_state.current_pdf = uploaded_file.name
            st.session_state.qa_chain = create_qa_chain(vectorstore)

            st.success(f"✅ *{uploaded_file.name}* loaded successfully!")

        except Exception as e:
            st.error(f"Failed to process PDF: {str(e)}")
            st.stop()

    question = st.text_input("Ask any question from the PDF:", placeholder="What is Newton's second law?")

    if question and st.session_state.qa_chain:
        with st.spinner("Finding answer..."):
            try:
                response = st.session_state.qa_chain.invoke({"query": question})

                st.markdown("""
                <div style="background:#FFFFFF; border:1px solid #F0E6F5; border-radius:24px; padding:20px; margin-top:10px; box-shadow: 0 8px 32px rgba(157, 78, 221, 0.08);">
                <h3 style="margin-top:0; color:#1A1A1A">🧠 Answer</h3>
                </div>
                """, unsafe_allow_html=True)
                st.write(response["result"])

                st.markdown("""
                <div style="background:#FFFFFF; border:1px solid #F0E6F5; border-radius:24px; padding:20px; margin-top:20px; box-shadow: 0 8px 32px rgba(157, 78, 221, 0.08);">
                <h3 style="margin-top:0; color:#1A1A1A;">📖 Sources</h3>
                </div>
                """, unsafe_allow_html=True)

                seen = set()
                for doc in response.get("source_documents", []):
                    page = doc.metadata.get("page")
                    if page is not None and page not in seen:
                        st.write(f"• Page *{page + 1}*")
                        seen.add(page)

                import urllib.parse
                search_query = urllib.parse.quote(question)

                st.markdown(f"""
                <div style="background:#FFFFFF; border:1px solid #F0E6F5; border-radius:24px; padding:20px; margin-top:20px; box-shadow: 0 8px 32px rgba(157, 78, 221, 0.08);">
                <h3 style="margin-top:0; color:#1A1A1A;">🔗 Explore More</h3>
                <p><a href="https://www.google.com/search?q={search_query}" target="_blank" style="color:#C77DFF; font-weight:600;">🔍 Search Google for "{question}"</a></p>
                <p><a href="https://www.youtube.com/results?search_query={search_query}" target="_blank" style="color:#FF8FAB; font-weight:600;">▶️ Search YouTube for "{question}"</a></p>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error while generating response: {e}")

else:
    st.info("👆 Upload a PDF to get started")