import os
from dotenv import load_dotenv
from enum import Enum

load_dotenv()

class GroqModel(str, Enum):
    """Modelos disponíveis na Groq"""
    LLAMA_3_1_70B = "llama-3.1-70b-versatile"
    LLAMA_3_1_8B = "llama-3.1-8b-instant"
    MIXTRAL_8X7B = "mixtral-8x7b-32768"
    GEMMA_7B = "gemma-7b-it"

class Config:
    # Groq
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = GroqModel.LLAMA_3_1_70B  # Modelo padrão
    
    # Pinecone
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
    
    # Embeddings (usaremos modelo local para evitar custos)
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384  # Dimensão do modelo acima
    
    # Paths
    DATA_PATH = "data"
    VECTOR_STORE_PATH = "vector_store"
    
    # Chatbot
    TEMPERATURE = 0.1
    MAX_TOKENS = 2000  # Groq permite mais tokens
    TOP_K = 5  # Número de documentos para retrieval
    
    @classmethod
    def validate_config(cls):
        """Validar configurações necessárias"""
        if not cls.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY não encontrada no .env")
        if not cls.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY não encontrada no .env")
        return True