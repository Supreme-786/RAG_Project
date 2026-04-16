from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM


def query_rag(question):
    # 🔹 Load embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 🔹 Load FAISS vector database
    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    # 🔹 Retrieve top relevant documents
    docs = vectorstore.similarity_search(question, k=5)

    # 🔹 Prepare context
    context = "\n\n".join([doc.page_content[:500] for doc in docs])

    # 🔹 Extract sources
    sources = list(set([doc.metadata.get("source", "Unknown") for doc in docs]))

    # 🔹 Load Ollama LLM (make sure it's running)
    llm = OllamaLLM(model="llama3")

    # 🔹 Prompt Engineering
    prompt = f"""
You are an expert IT infrastructure engineer.

Answer the question using ONLY the context below.

If the question is about troubleshooting, provide:
- Step-by-step solution
- Possible causes
- Recommended actions

If the context is insufficient, say "Not enough information available".

Context:
{context}

Question: {question}

Answer clearly in bullet points.
"""

    # 🔹 Generate response
    answer = llm.invoke(prompt)

    return answer, sources


if __name__ == "__main__":
    print("💬 RAG Assistant (Ollama Powered)")
    print("Type 'exit' to quit\n")

    while True:
        q = input("Enter your question: ")

        if q.lower() == "exit":
            break

        answer, sources = query_rag(q)

        print("\n🧠 ANSWER:\n", answer)

        print("\n📚 SOURCES:")
        for s in sources:
            print("-", s)

        print("\n" + "-"*50 + "\n")