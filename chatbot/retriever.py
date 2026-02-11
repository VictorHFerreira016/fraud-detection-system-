from langchain_groq import ChatGroq
from chatbot.vector_store import VectorStoreManager
from chatbot.config import Config

class Retriever:
    def __init__(self):
        self.config = Config()
        self.vector_store_manager = VectorStoreManager()
        
        # Initialize Groq LLM
        self.llm = ChatGroq(
            temperature=self.config.TEMPERATURE,
            model_name=self.config.GROQ_MODEL.value,
            groq_api_key=self.config.GROQ_API_KEY,
            max_tokens=self.config.MAX_TOKENS
        )
    
    def retrieve_documents(self, query: str, top_k: int = None):
        """Retrieve relevant documents for a query"""
        top_k = top_k or self.config.TOP_K
        return self.vector_store_manager.query_vector_store(query, top_k)
    
    def format_context(self, documents):
        """Format retrieved documents as context"""
        if not documents:
            return "Não foram encontradas informações relevantes no banco de dados."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            content = doc.page_content
            metadata = doc.metadata
            
            source_info = f"Fonte: {metadata.get('source', 'desconhecida')}"
            if metadata.get('type'):
                source_info += f" | Tipo: {metadata['type']}"
            
            context_parts.append(f"[Documento {i}] {source_info}\n{content}\n")
        
        return "\n---\n".join(context_parts)