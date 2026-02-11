import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Sistema de Detecção de Fraude",
    page_icon="https://img.icons8.com/clouds/200/000000/truck.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

col1, col2, col3 = st.columns([1, 2, 1])

with col1:
    st.image("https://img.icons8.com/clouds/200/000000/truck.png", width=200)

with col2:
    st.markdown('<div class="main-header">Sistema de Detecção de Fraude em Logística</div>', unsafe_allow_html=True)


st.markdown('<div class="sub-header">Análise Inteligente de Operações de Transporte com Machine Learning</div>', unsafe_allow_html=True)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #ffffff;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ffffff;
        text-align: center;
        margin-bottom: 3rem;
    }
    .feature-box {
        background-color: #415a77;
        color: #e0e1dd;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: gray;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("---")

st.header("Visão Geral")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="feature-box">
        <h3>🎯 Objetivo</h3>
        <p>Sistema completo para detectar e prevenir fraudes em operações logísticas, 
        utilizando análise de dados e algoritmos de Machine Learning para identificar 
        padrões suspeitos em tempo real.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # modificar
    st.markdown("""
    <div class="feature-box">
        <h3>📊 Dados Analisados</h3>
        <ul>
            <li><b>1.000</b> viagens registradas</li>
            <li><b>50</b> motoristas monitorados</li>
            <li><b>30</b> veículos em operação</li>
            <li><b>Múltiplas</b> variáveis operacionais</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-box">
        <h3>🔍 Indicadores de Fraude</h3>
        <ul>
            <li>Perda anormal de peso da carga</li>
            <li>Consumo excessivo de combustível</li>
            <li>Alterações não autorizadas de rota</li>
            <li>Paradas não previstas no trajeto</li>
            <li>Histórico de fraudes do motorista</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="feature-box">
        <h3>🤖 Tecnologias</h3>
        <ul>
            <li><b>Random Forest</b> - Ensemble learning</li>
            <li><b>XGBoost</b> - Gradient boosting</li>
            <li><b>LightGBM</b> - ML otimizado</li>
            <li><b>SMOTE</b> - Balanceamento de classes</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

st.header("⚙️ Funcionalidades do Sistema")

tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🎯 Previsões", "💬 Chatbot (Em breve)"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Análise Exploratória
        
        - **Estatísticas Gerais**: Visão completa das operações
        - **Análise Temporal**: Evolução de fraudes ao longo do tempo
        - **Perfil de Motoristas**: Identificação de comportamentos de risco
        - **Análise de Veículos**: Performance por tipo de veículo
        - **Rotas Críticas**: Identificação de trajetos problemáticos
        """)
        
    with col2:
        st.markdown("""
        ### Visualizações Interativas
        
        - Gráficos de distribuição de fraudes
        - Mapas de calor de correlações
        - Séries temporais de incidentes
        - Rankings de risco por motorista
        - Análise de padrões operacionais
        """)

with tab2:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Modelos de ML
        
        - **Treinamento**: Múltiplos algoritmos comparados
        - **Avaliação**: Métricas completas de performance
        - **Importância de Features**: Principais indicadores
        - **Validação Cruzada**: Robustez do modelo
        - **Curvas ROC e Precision-Recall**: Análise detalhada
        """)
        
    with col2:
        st.markdown("""
        ### Previsão em Tempo Real
        
        - Entrada manual de dados da viagem
        - Cálculo automático de features
        - Predição de probabilidade de fraude
        - Classificação de nível de risco
        - Recomendações de ação
        """)

with tab3:
    st.info("🚧 **Em Desenvolvimento**: Chatbot com RAG (Retrieval Augmented Generation) para consultas sobre operações, motoristas e veículos.")
    
    st.markdown("""
    ### Funcionalidades Planejadas:
    
    - 💬 Respostas em linguagem natural
    - 📚 Busca em base de conhecimento
    - 📊 Consultas sobre estatísticas
    - 👤 Informações sobre motoristas
    - 🚛 Detalhes de veículos e manutenção
    - 📈 Análise de tendências
    """)

st.markdown("---")

# Como Usar
st.header("🚀 Como Usar o Sistema")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-box">
        <h4>1️⃣ Dashboard</h4>
        <p>Explore os dados e visualize estatísticas gerais, análises de fraudes e perfis de risco.</p>
        <p><b>➡️ Acesse pela barra lateral</b></p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-box">
        <h4>2️⃣ Previsões</h4>
        <p>Treine modelos de ML e faça previsões de fraude para novas viagens em tempo real.</p>
        <p><b>➡️ Acesse pela barra lateral</b></p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-box">
        <h4>3️⃣ Análise</h4>
        <p>Interprete os resultados e tome decisões baseadas em dados para prevenir fraudes.</p>
        <p><b>➡️ Use as métricas e insights</b></p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

st.header("ℹ️ Sobre o Projeto")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### 📦 Tecnologias Utilizadas
    
    - **Frontend**: Streamlit
    - **Data Science**: Pandas, NumPy
    - **Machine Learning**: Scikit-learn, XGBoost, LightGBM
    - **Visualização**: Plotly, Seaborn, Matplotlib
    - **Balanceamento**: Imbalanced-learn (SMOTE)
    """)

with col2:
    st.markdown("""
    ### 🎓 Objetivo Educacional
    
    Este projeto foi desenvolvido como parte de um portfólio de Ciência de Dados e IA,
    demonstrando habilidades em:
    
    - Análise exploratória de dados
    - Feature engineering
    - Modelagem preditiva
    - Deployment de aplicações ML
    - Desenvolvimento web com Streamlit
    """)

st.markdown("---")

# Footer
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>Desenvolvido com ❤️ para demonstrar habilidades em Data Science e Machine Learning</p>
    <p>📧 Contato • 💼 LinkedIn • 🔗 GitHub</p>
</div>
""", unsafe_allow_html=True)
