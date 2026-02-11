import streamlit as st # type: ignore
import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).parent.parent))
from chatbot.graph import ChatbotGraph

st.set_page_config(
    page_title="🤖 ChatBot - Análise de Fraudes",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #f0f2f6;
        border-left: 4px solid #4e8cff;
    }
    .assistant-message {
        background-color: #f8f9fa;
        border-left: 4px solid #00cc88;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

# Inicializar o chatbot
@st.cache_resource(show_spinner="Inicializando ChatBot com Groq...")
def init_chatbot():
    return ChatbotGraph()

# Título
st.title("🤖 ChatBot de Análise de Fraudes")
st.markdown("""
**IA especializada em análise de fraudes logísticas**  
Usando Groq (Llama 3.1 70B) + RAG + PineconeDB para respostas rápidas e precisas.
""")

# Sidebar com exemplos e configurações
with st.sidebar:
    st.header("⚙️ Configurações")
    
    # Modelo seleção
    model_option = st.selectbox(
        "Modelo Groq:",
        ["llama-3.1-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
        index=0
    )
    
    st.divider()
    
    st.header("💡 Exemplos de Perguntas")
    
    example_categories = {
        "📊 Estatísticas Gerais": [
            "Qual é a taxa geral de fraudes?",
            "Quantas viagens fraudulentas foram detectadas?",
            "Qual o valor total perdido com fraudes?"
        ],
        "👤 Análise de Motoristas": [
            "Quais são os motoristas com mais fraudes?",
            "Mostre motoristas com taxa de fraude acima de 10%",
            "Qual a relação entre avaliação e fraudes?"
        ],
        "🚚 Análise de Veículos": [
            "Quais tipos de veículo têm mais fraudes?",
            "Mostre veículos com histórico suspeito",
            "Como a capacidade do veículo se relaciona com fraudes?"
        ],
        "📈 Análise Temporal": [
            "Como evoluiu a taxa de fraude nos últimos meses?",
            "Existe sazonalidade nas fraudes?",
            "Qual mês teve mais fraudes?"
        ],
        "🔍 Indicadores de Risco": [
            "Quais são os principais indicadores de fraude?",
            "Paradas não previstas indicam fraude?",
            "Alterações de rota são comuns em fraudes?"
        ]
    }
    
    for category, questions in example_categories.items():
        with st.expander(category):
            for question in questions:
                if st.button(f"• {question}", key=f"ex_{question}", use_container_width=True):
                    st.session_state.example_question = question
    
    st.divider()
    
    # Botões de ação
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Limpar Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()
    
    with col2:
        if st.button("🔄 Reiniciar", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
    
    # Informações do sistema
    st.divider()
    st.caption(f"Modelo: {model_option}")
    st.caption("Status: ✅ Conectado ao Groq")
    st.caption("Modo: RAG com PineconeDB")

# Inicializar estado da sessão
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Container principal
main_container = st.container()

with main_container:
    # Exibir histórico do chat
    chat_placeholder = st.empty()
    
    with chat_placeholder.container():
        for message in st.session_state.messages:
            if message["role"] == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(message["content"])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(message["content"])
                    
                    # Mostrar fontes se disponível
                    if "metadata" in message and "sources" in message["metadata"]:
                        st.caption(f"📚 Fontes usadas: {message['metadata']['sources']} documentos")

    # Input do usuário
    user_input = st.chat_input(
        "Digite sua pergunta sobre fraudes, motoristas, veículos ou dados...",
        key="user_input"
    )
    
    # Processar input do usuário
    if user_input:
        # Adicionar mensagem do usuário
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Exibir mensagem imediatamente
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)
        
        # Gerar resposta
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Consultando banco de dados e gerando resposta..."):
                try:
                    chatbot = init_chatbot()
                    start_time = time.time()
                    
                    result = chatbot.invoke(user_input, st.session_state.chat_history)
                    
                    # Adicionar metadados à resposta
                    response_metadata = {
                        "sources": result.get("sources", 0),
                        "model": "Groq Llama 3.1",
                        "response_time": f"{time.time() - start_time:.2f}s"
                    }
                    
                    # Exibir resposta
                    st.markdown(result["answer"])
                    
                    # Mostrar informações de fonte
                    if result.get("sources", 0) > 0:
                        st.caption(f"📚 Baseado em {result['sources']} fontes confiáveis | ⚡ {response_metadata['response_time']}")
                    
                    # Adicionar resposta ao histórico
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": result["answer"],
                        "metadata": response_metadata
                    })
                    
                except Exception as e:
                    error_msg = f"❌ Erro ao processar: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Processar questão de exemplo
if hasattr(st.session_state, 'example_question'):
    example = st.session_state.example_question
    del st.session_state.example_question
    
    # Usar o input do usuário para processar o exemplo
    st.session_state.user_input = example
    st.rerun()

# Footer
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("🤖 Groq API")
with col2:
    st.caption("📊 RAG com PineconeDB")
with col3:
    st.caption("⚡ Respostas em tempo real")