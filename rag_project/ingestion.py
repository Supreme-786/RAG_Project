from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import requests
from bs4 import BeautifulSoup


# 🔹 PDF PATHS (ADD MORE HERE)
PDF_PATHS = [
    "data/dell_r660xs.pdf"
]


# 🔹 WEB URLS (YOU CAN KEEP ADDING HERE)
URLS = [
    "https://www.nutanix.com/solutions/end-user-computing",
    "https://apparity.com/euc-resources/spreadsheet-euc-documents/",
    "https://www.ibm.com/docs/en/storage-protect/8.1.25?topic=pdf-files",
    "https://www.dell.com/en-us/lp/dt/end-user-computing",
    "https://eucscore.com/docs/tools.html"
]


# 🔹 Load PDFs
def load_pdfs():
    documents = []

    for path in PDF_PATHS:
        try:
            loader = PyPDFLoader(path)
            docs = loader.load()

            # Add source metadata
            for doc in docs:
                doc.metadata["source"] = path

            documents.extend(docs)

        except Exception as e:
            print(f"❌ Error loading PDF {path}: {e}")

    return documents


# 🔹 Load Webpages
def load_webpages():
    documents = []

    for url in URLS:
        try:
            response = requests.get(url, timeout=10)

            if response.status_code != 200:
                print(f"⚠️ Failed URL: {url}")
                continue

            soup = BeautifulSoup(response.text, "html.parser")

            # Remove unwanted elements
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.extract()

            text = soup.get_text(separator="\n")

            # Clean empty lines
            lines = [line.strip() for line in text.split("\n") if line.strip()]
            clean_text = "\n".join(lines)

            documents.append(
                Document(
                    page_content=clean_text,
                    metadata={"source": url}
                )
            )

            print(f"✅ Loaded: {url}")

        except Exception as e:
            print(f"❌ Error loading {url}: {e}")

    return documents


# 🔹 Combine + Chunk
def load_and_split():
    print("🔄 Loading PDFs...")
    pdf_docs = load_pdfs()

    print("🔄 Loading Webpages...")
    web_docs = load_webpages()

    all_docs = pdf_docs + web_docs

    print(f"📄 Total raw documents: {len(all_docs)}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(all_docs)

    print(f"🔹 Total chunks created: {len(chunks)}")

    return chunks


if __name__ == "__main__":
    chunks = load_and_split()