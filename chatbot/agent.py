from typing import TypedDict, List
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from chatbot.config import Config
from chatbot.retriever import Retriever

class AgentState(TypedDict):
    question: str
    context: List[Document]
    answer: str
    chat_history: List[dict]
    metadata: dict

class ChatbotAgent:
    def __init__(self):
        self.config = Config()
        self.retriever = Retriever()
        
        self.llm = ChatGroq(
            temperature=self.config.TEMPERATURE,
            model_name=self.config.GROQ_MODEL.value,
            groq_api_key=self.config.GROQ_API_KEY,
            max_tokens=self.config.MAX_TOKENS
        )
        
        # System prompt otimizado para análise de fraudes
        self.system_prompt = """Você é um assistente especializado em análise de fraudes em logística, 
        com acesso a dados detalhados de viagens, motoristas, veículos e operações.

        SUAS CARACTERÍSTICAS:
        1. Especialista em detecção de fraudes em transporte rodoviário
        2. Analista de dados com foco em logística
        3. Conhece profundamente indicadores de risco
        4. Fornece respostas baseadas em dados concretos

        SUAS RESPONSABILIDADES:
        1. Analisar padrões de fraude
        2. Identificar motoristas e veículos de risco
        3. Explicar métricas e indicadores
        4. Fornecer insights acionáveis
        5. Responder de forma clara e estruturada

        DIRETRIZES DE RESPOSTA:
        - Use o contexto fornecido para embasar suas respostas
        - Seja específico com números e porcentagens quando disponível
        - Destaque fatores de risco e recomendações
        - Use formatação clara (títulos, listas, destaques)
        - Se não souber, diga claramente "Não tenho informações suficientes"
        - Mantenha o foco em logística e prevenção de fraudes

        CONTEXTO DISPONÍVEL:
        {context}

        HISTÓRICO DA CONVERSA:
        {chat_history}
        """
        
    def format_chat_history(self, chat_history: List[dict]):
        """Format chat history for the prompt"""
        if not chat_history:
            return "Esta é a primeira pergunta da conversa."
        
        formatted = []
        for msg in chat_history[-3:]:  # Últimas 3 mensagens (para contexto)
            role = "Humano" if msg["role"] == "user" else "Assistente"
            formatted.append(f"{role}: {msg['content']}")
        
        return "\n".join(formatted)
    
    def generate_response(self, state: AgentState):
        """Generate response using RAG"""
        # 1. Retrieve relevant documents
        context_docs = self.retriever.retrieve_documents(state["question"])
        
        # 2. Format context
        context_text = self.retriever.format_context(context_docs)
        
        # 3. Format chat history
        chat_history_text = self.format_chat_history(state.get("chat_history", []))
        
        # 4. Create messages
        messages = [
            SystemMessage(content=self.system_prompt.format(
                context=context_text,
                chat_history=chat_history_text
            )),
            HumanMessage(content=state["question"])
        ]
        
        # 5. Generate response
        response = self.llm.invoke(messages)
        
        # 6. Update state
        state["context"] = context_docs
        state["answer"] = response.content
        state["metadata"] = {
            "sources_used": len(context_docs),
            "model_used": self.config.GROQ_MODEL.value,
            "retrieval_time": "N/A"
        }
        
        return state