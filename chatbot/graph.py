from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from chatbot.agent import ChatbotAgent, AgentState

class ChatbotGraph:
    def __init__(self):
        self.agent = ChatbotAgent()
        self.graph = self._create_graph()
    
    def _create_graph(self):
        """Create the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("validate", self._validate_node)
        
        # Add edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "validate")
        workflow.add_conditional_edges(
            "validate",
            self._should_continue,
            {
                "end": END,
                "continue": "generate"
            }
        )
        
        return workflow.compile()
    
    def _retrieve_node(self, state: AgentState):
        """Node to retrieve relevant context"""
        state["context"] = self.agent.retriever.retrieve_documents(state["question"])
        return state
    
    def _generate_node(self, state: AgentState):
        """Node to generate response"""
        return self.agent.generate_response(state)
    
    def _validate_node(self, state: AgentState):
        """Node to validate if response is satisfactory"""
        # Poderia adicionar validação de qualidade aqui
        # Por enquanto, apenas retorna
        return state
    
    def _should_continue(self, state: AgentState):
        """Determine if we should continue or end"""
        # Sempre termina após uma geração (para simplicidade)
        # Poderia ter loop para perguntas de esclarecimento
        return "end"
    
    def invoke(self, question: str, chat_history: List[dict] = None):
        """Invoke the graph with a question"""
        initial_state = AgentState(
            question=question,
            context=[],
            answer="",
            chat_history=chat_history or [],
            metadata={}
        )
        
        try:
            result = self.graph.invoke(initial_state)
            
            # Update chat history
            if chat_history is not None:
                chat_history.append({"role": "user", "content": question})
                chat_history.append({"role": "assistant", "content": result["answer"]})
            
            return {
                "answer": result["answer"],
                "sources": len(result["context"]),
                "metadata": result["metadata"]
            }
            
        except Exception as e:
            return {
                "answer": f"❌ Erro ao processar sua pergunta: {str(e)}",
                "sources": 0,
                "metadata": {"error": str(e)}
            }