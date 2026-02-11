# 🚚 Sistema de Detecção de Fraude em Logística

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31.0-red.svg)
![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20LightGBM-green.svg)

Sistema completo de detecção de fraudes em operações logísticas utilizando Machine Learning e visualizações interativas.

## 📋 Visão Geral

Este projeto implementa um sistema robusto para detectar fraudes em operações de transporte, analisando padrões suspeitos em:
- Desvios de peso entre saída e chegada
- Consumo anormal de combustível
- Alterações de rota não autorizadas
- Paradas não previstas
- Histórico de motoristas

## 🎯 Funcionalidades

### Dashboard de Análise
- Estatísticas gerais das operações
- Análise de fraudes por período
- Perfil de motoristas de risco
- Análise de veículos e rotas
- Métricas de desempenho operacional

### Sistema de Previsão
- Modelo de Machine Learning para detecção de fraude
- Análise de importância de features
- Métricas de performance (Precision, Recall, F1-Score)
- Previsão em tempo real
- Análise de risco de motoristas

### Chatbot RAG (Em desenvolvimento)
- Respostas sobre operações da empresa
- Consultas sobre motoristas e veículos
- Análise de histórico de viagens

## 🏗️ Estrutura do Projeto

```
logistica_fraud_detection/
│
├── data/                          # Dados da aplicação
│   ├── motoristas.csv
│   ├── veiculos.csv
│   ├── viagens.csv
│   └── operacoes_viagem.csv
│
├── models/                        # Modelos treinados
│   ├── fraud_detector.pkl
│   └── scaler.pkl
│
├── pages/                         # Páginas Streamlit
│   ├── 1_📊_Dashboard.py
│   └── 2_🎯_Previsões.py
│
├── utils/                         # Funções auxiliares
│   ├── data_loader.py
│   ├── feature_engineering.py
│   └── ml_models.py
│
├── assets/                        # Recursos estáticos
│
├── Home.py                        # Página principal
├── requirements.txt               # Dependências
└── README.md                      # Documentação
```

## 🚀 Como Usar

### Instalação

1. Clone o repositório:
```bash
git clone <seu-repositorio>
cd logistica_fraud_detection
```

2. Crie um ambiente virtual:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

### Executar a Aplicação

```bash
streamlit run Home.py
```

A aplicação estará disponível em `http://localhost:8501`

## 📊 Dados

O sistema utiliza 5 datasets principais:

1. **motoristas.csv** - Informações dos motoristas
   - ID, nome, idade, tempo de empresa
   - Avaliação média e total de viagens
   - Histórico de fraudes

2. **veiculos.csv** - Dados dos veículos
   - Tipo, ano de fabricação
   - Capacidade e consumo médio

3. **viagens.csv** - Registro de viagens
   - Origem, destino, distância
   - Tempos previstos vs reais
   - Valores de frete

4. **operacoes_viagem.csv** - Detalhes operacionais
   - Pesos de saída e chegada
   - Combustível previsto vs real
   - Paradas e alterações de rota
   - **Label de fraude**

## 🤖 Modelos de Machine Learning

O sistema implementa múltiplos algoritmos:
- **Random Forest** - Modelo ensemble baseado em árvores
- **XGBoost** - Gradient boosting otimizado
- **LightGBM** - Gradient boosting leve e eficiente

### Features Principais
- Diferença percentual de peso
- Diferença percentual de combustível
- Número de paradas não previstas
- Alteração de rota (binário)
- Histórico de fraudes do motorista
- Avaliação média do motorista
- Tempo de empresa

## 📈 Métricas de Performance

O sistema monitora:
- **Accuracy** - Acurácia geral
- **Precision** - Precisão na detecção de fraudes
- **Recall** - Taxa de detecção de fraudes
- **F1-Score** - Média harmônica
- **ROC-AUC** - Área sob a curva ROC

## 🔧 Tecnologias Utilizadas

- **Python 3.9+** - Linguagem principal
- **Streamlit** - Interface web interativa
- **Pandas** - Manipulação de dados
- **Scikit-learn** - Machine Learning
- **XGBoost / LightGBM** - Modelos avançados
- **Plotly** - Visualizações interativas
- **Imbalanced-learn** - Tratamento de desbalanceamento

## 👨‍💻 Autor

Projeto desenvolvido para portfólio de Ciência de Dados e IA.

## 📝 Licença

Este projeto é de código aberto para fins educacionais.

## 🔮 Próximos Passos

- [ ] Implementar chatbot RAG com LangChain
- [ ] Adicionar autenticação de usuários
- [ ] Implementar sistema de alertas em tempo real
- [ ] Criar API REST para integração
- [ ] Adicionar testes automatizados
- [ ] Deploy em cloud (AWS/GCP/Azure)

## 📧 Contato

Para dúvidas ou sugestões, entre em contato através do GitHub.
