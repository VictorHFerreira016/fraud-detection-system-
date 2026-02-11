from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from fastembed import TextEmbedding
from chatbot.config import Config
import torch

class EmbeddingManager:
    """Gerenciador de embeddings locais (sem custos)"""
    
    def __init__(self, model_name: str = None):
        self.config = Config()
        self.model_name = model_name or self.config.EMBEDDING_MODEL
        
        # Usar FastEmbed (mais rápido) ou SentenceTransformers
        try:
            print(f"🔄 Carregando modelo de embeddings: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.use_fastembed = False
        except Exception as e:
            print(f"⚠️ Erro com SentenceTransformers, usando FastEmbed: {e}")
            self.model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
            self.use_fastembed = True
            
        self.dimension = self.config.EMBEDDING_DIMENSION
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Gerar embeddings para uma lista de textos"""
        if self.use_fastembed:
            # FastEmbed
            embeddings = list(self.model.embed(texts))
            return [emb.tolist() for emb in embeddings]
        else:
            # SentenceTransformers
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Gerar embedding para uma query"""
        if self.use_fastembed:
            embedding = next(self.model.embed([text]))
            return embedding.tolist()
        else:
            embedding = self.model.encode([text], convert_to_numpy=True)
            return embedding[0].tolist()
    
    def get_dimension(self) -> int:
        """Retornar dimensão dos embeddings"""
        return self.dimension