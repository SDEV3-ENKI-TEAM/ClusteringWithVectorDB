from langchain.schema import Document
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from sentence_transformers import SentenceTransformer
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

embedding_model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

vectorstore = Chroma(
    collection_name="my_log_db",
    embedding_function=embedding_model,
    persist_directory="./chroma_db"
)

collection = vectorstore._collection

# 검색기
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.7},  
)
