import hashlib
import os
import re
import tempfile
from typing import List, Dict

import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


class RAGAgent:
    """
    Retrieval-Augmented Generation (RAG) agent for querying documents using Gemini.
    """
    LLM_MODEL = "models/gemini-3.5-flash-lite"
    EMBEDDING_MODEL = "models/gemini-embedding-001"  # change to "models/embedding-001" if this is not found
    USE_LOCAL_EMBEDDINGS = False  # kept so app.py does not break; local embeddings removed
    CHROMA_DB_PATH = "chroma_db"

    PROMPT_TEMPLATE = """You are a helpful assistant answering questions based on provided documents.
Use only the context below. If the answer is not in the context, say you could not find it in the documents.
If there are multiple questions, answer each one separately in the order asked.

Context from documents:
{context}

Question: {question}

Answer:"""

    def __init__(self):
        """Initialize the RAG agent with LLM and vector store."""
        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError(
                "GOOGLE_API_KEY environment variable not set. "
                "Please set your Google API key to use the RAG Agent."
            )

        self.llm = ChatGoogleGenerativeAI(
            model=self.LLM_MODEL,
            temperature=0.3,
        )

        self.embeddings = GoogleGenerativeAIEmbeddings(model=self.EMBEDDING_MODEL)

        self.text_splitter = TokenTextSplitter(
            chunk_size=512,
            chunk_overlap=50,
            encoding_name="cl100k_base",
        )

        self.prompt = PromptTemplate(
            template=self.PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

        self.chroma_client = chromadb.PersistentClient(path=self.CHROMA_DB_PATH)
        self.latest_collection_path = os.path.join(
            self.CHROMA_DB_PATH, "latest_collection.txt"
        )
        self.active_collection_name = self._load_latest_collection_name()
        self.vector_store = (
            self._initialize_vector_store(self.active_collection_name)
            if self.active_collection_name
            else None
        )
        self._setup_retriever()

    def _load_latest_collection_name(self):
        if not os.path.exists(self.latest_collection_path):
            return None

        with open(self.latest_collection_path, encoding="utf-8") as marker:
            collection_name = marker.read().strip()

        if len(collection_name) != 63 or any(
            character not in "0123456789abcdef" for character in collection_name
        ):
            raise ValueError("Invalid latest document collection marker.")

        return collection_name

    def _initialize_vector_store(self, collection_name: str) -> Chroma:
        """Initialize or load a document-specific Chroma collection."""
        return Chroma(
            client=self.chroma_client,
            collection_name=collection_name,
            embedding_function=self.embeddings,
        )

    def _setup_retriever(self):
        """MMR retriever: relevant and diverse passages."""
        self.retriever = None
        if self.vector_store is None:
            return

        self.retriever = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 5,
                "fetch_k": 20,
                "lambda_mult": 0.5,
            },
        )

    def process_file(self, uploaded_file) -> int:
        """
        Process an uploaded PDF or TXT file and add it to the vector store.
        Returns the number of chunks added.
        """
        file_name = uploaded_file.name.lower()
        if file_name.endswith(".pdf"):
            suffix = ".pdf"
        elif file_name.endswith(".txt"):
            suffix = ".txt"
        else:
            raise ValueError("Unsupported file type. Only PDF and TXT files are supported.")

        content_hash = hashlib.sha256(uploaded_file.getbuffer()).hexdigest()
        collection_name = content_hash[:63]
        vector_store = self._initialize_vector_store(collection_name)
        existing_ids = vector_store.get().get("ids", [])

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name

        try:
            chunks = []
            if not existing_ids:
                if suffix == ".pdf":
                    loader = PyPDFLoader(tmp_path)
                else:
                    loader = TextLoader(tmp_path, encoding="utf-8")

                documents = loader.load()

                # The temp path would otherwise show up as the "source" name
                for doc in documents:
                    doc.metadata["source"] = uploaded_file.name

                chunks = self.text_splitter.split_documents(documents)
                if chunks:
                    vector_store.add_documents(chunks)

            self.active_collection_name = collection_name
            self.vector_store = vector_store
            with open(self.latest_collection_path, "w", encoding="utf-8") as marker:
                marker.write(collection_name)

            self._setup_retriever()
            return len(chunks)
        finally:
            os.unlink(tmp_path)

    def query(self, question: str, chat_history: List[Dict]) -> Dict:
        """
        Query the RAG system. Returns a dict with 'answer' and 'sources'.
        """
        try:
            if self.get_document_count() == 0:
                return {
                    "answer": "No documents have been indexed yet. Please upload a document first.",
                    "sources": [],
                }

            questions = [
                part.strip()
                for part in re.split(r"(?<=\?)\s*|\n+", question.strip())
                if part.strip()
            ]
            docs_by_key = {}
            for subquestion in questions:
                for doc in self.retriever.invoke(subquestion):
                    key = (
                        doc.metadata.get("source"),
                        doc.metadata.get("page"),
                        doc.page_content,
                    )
                    docs_by_key.setdefault(key, doc)

            docs = list(docs_by_key.values())
            context = "\n\n".join(doc.page_content for doc in docs)
            answer = self.chain.invoke({"context": context, "question": question})

            sources = []
            for doc in docs:
                source_name = doc.metadata.get("source", "Unknown")
                if isinstance(source_name, str):
                    source_name = source_name.replace("\\", "/").split("/")[-1]

                # PyPDF pages are 0-indexed, so add 1. TXT files have no pages.
                if "page" in doc.metadata:
                    page = doc.metadata["page"] + 1
                else:
                    page = "N/A"

                sources.append({"source": source_name, "page": page})

            return {"answer": answer, "sources": sources}
        except Exception as e:
            import traceback
            print(f"Query error: {traceback.format_exc()}")
            return {
                "answer": f"Error processing query: {str(e)}\n\nPlease check the console for more details.",
                "sources": [],
            }

    def get_document_count(self) -> int:
        """Get the number of chunks in the vector store."""
        if self.vector_store is None:
            return 0

        try:
            all_docs = self.vector_store.get()
            if all_docs and "ids" in all_docs:
                return len(all_docs["ids"])
            return 0
        except Exception as e:
            print(f"Error getting document count: {e}")
            return 0

    def clear_database(self):
        """Clear the vector database."""
        for collection in self.chroma_client.list_collections():
            collection_name = (
                collection if isinstance(collection, str) else collection.name
            )
            self.chroma_client.delete_collection(collection_name)

        if os.path.exists(self.latest_collection_path):
            os.remove(self.latest_collection_path)

        self.active_collection_name = None
        self.vector_store = None
        self._setup_retriever()
