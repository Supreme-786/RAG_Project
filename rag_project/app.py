import streamlit as st
st.set_page_config(page_title="RAG IT Assistant", layout="wide")
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

# ---------------------------
# Load once (cache for speed)
# ---------------------------
@st.cache_resource
def load_rag_components():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    llm = OllamaLLM(model="llama3")

    return vectorstore, llm


vectorstore, llm = load_rag_components()

# ---------------------------
# UI CONFIG
# ---------------------------

st.title("💬 IT Infrastructure RAG Assistant")
st.write("Ask questions about servers, networking, firewall, EUC, etc.")

# ---------------------------
# CHAT HISTORY
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------
# USER INPUT
# ---------------------------
if prompt := st.chat_input("Ask your question..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # ---------------------------
    # RAG PIPELINE
    # ---------------------------
    docs = vectorstore.similarity_search(prompt, k=5)

    context = "\n\n".join([doc.page_content[:500] for doc in docs])
    sources = list(set([doc.metadata.get("source", "Unknown") for doc in docs]))

    rag_prompt = f"""
You are an expert IT infrastructure engineer.

Answer the question using ONLY the context below.

If the question is about troubleshooting, provide:
- Step-by-step solution
- Possible causes
- Recommended actions

If the context is insufficient, say "Not enough information available".

Context:
{context}

Question: {prompt}

Answer clearly in bullet points.
"""

    response = llm.invoke(rag_prompt)

    # ---------------------------
    # SHOW RESPONSE
    # ---------------------------
    with st.chat_message("assistant"):
        st.markdown(response)

        st.markdown("### 📚 Sources:")
        for s in sources:
            st.write(f"- {s}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })