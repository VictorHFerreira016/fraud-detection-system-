import streamlit as st # type: ignore
import pandas as pd
import plotly.express as px # type: ignore
import plotly.graph_objects as go # type: ignore
from plotly.subplots import make_subplots # type: ignore
import sys
from pathlib import Path
from utils.data_loader import (
    load_all_data, 
    get_fraud_statistics, 
    get_operational_metrics,
    load_motoristas,
    load_veiculos
)

sys.path.append(str(Path(__file__).parent.parent))

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")

st.title("📊 Dashboard de Análise")
st.markdown("Análise exploratória completa dos dados de logística e fraudes")

@st.cache_data
def load_data():
    return load_all_data()

with st.spinner("Carregando dados..."):
    df = load_data()
    df_motoristas = load_motoristas()
    df_veiculos = load_veiculos()
    fraud_stats = get_fraud_statistics(df)
    op_metrics = get_operational_metrics(df)

st.success(f"✅ Dados carregados: {len(df)} viagens")
st.header("📈 Métricas Principais")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Total de Viagens",
        f"{fraud_stats['total_viagens']:,}",
        delta=None
    )

with col2:
    st.metric(
        "Fraudes Detectadas",
        f"{fraud_stats['total_fraudes']:,}",
        delta=f"{fraud_stats['taxa_fraude']:.1f}%",
        delta_color="inverse"
    )

with col3:
    st.metric(
        "Valor Total Perdido",
        f"R$ {fraud_stats['valor_perdido']:,.2f}",
        delta_color="inverse"
    )

with col4:
    st.metric(
        "Distância Total",
        f"{op_metrics['distancia_total']:,.0f} km",
    )

with col5:
    st.metric(
        "Motoristas Ativos",
        f"{op_metrics['total_motoristas']}",
    )

st.markdown("---")

st.header("🔍 Análise de Fraudes")

col1, col2 = st.columns(2)

with col1:
    fraud_dist = df['fraude'].value_counts()
    fig = go.Figure(data=[go.Pie(
        labels=['Normal', 'Fraude'],
        values=fraud_dist.values,
        hole=0.4,
        marker_colors=['#2ecc71', '#e74c3c'],
        textinfo='label+percent+value'
    )])
    fig.update_layout(
        title="Distribuição de Fraudes",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fraudes_veiculo = df.groupby('tipo_veiculo')['fraude'].agg(['sum', 'count']).reset_index()
    fraudes_veiculo['taxa'] = (fraudes_veiculo['sum'] / fraudes_veiculo['count'] * 100).round(2)
    
    fig = px.bar(
        fraudes_veiculo,
        x='tipo_veiculo',
        y='sum',
        title='Fraudes por Tipo de Veículo',
        labels={'sum': 'Número de Fraudes', 'tipo_veiculo': 'Tipo de Veículo'},
        color='taxa',
        color_continuous_scale='Reds',
        text='sum'
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

st.header("📅 Análise Temporal")

df_temporal = df.copy()
df_temporal['mes'] = df_temporal['data_saida'].dt.to_period('M').astype(str)
df_temporal['semana'] = df_temporal['data_saida'].dt.to_period('W').astype(str)

fraudes_mes = df_temporal.groupby('mes')['fraude'].agg(['sum', 'count']).reset_index()
fraudes_mes['taxa'] = (fraudes_mes['sum'] / fraudes_mes['count'] * 100).round(2)

fig = make_subplots(specs=[[{"secondary_y": True}]])

fig.add_trace(
    go.Bar(name='Fraudes', x=fraudes_mes['mes'], y=fraudes_mes['sum'], marker_color='#e74c3c'),
    secondary_y=False
)

fig.add_trace(
    go.Scatter(name='Taxa (%)', x=fraudes_mes['mes'], y=fraudes_mes['taxa'], 
               mode='lines+markers', marker_color='#3498db', line=dict(width=3)),
    secondary_y=True
)

fig.update_layout(
    title='Evolução de Fraudes ao Longo do Tempo',
    xaxis_title='Mês',
    height=400
)
fig.update_yaxes(title_text="Número de Fraudes", secondary_y=False)
fig.update_yaxes(title_text="Taxa de Fraude (%)", secondary_y=True)

st.plotly_chart(fig, use_container_width=True)

st.header("👤 Análise de Motoristas")

col1, col2 = st.columns(2)

with col1:
    # Top 10 motoristas com mais fraudes
    motoristas_fraude = df.groupby('nome')['fraude'].agg(['sum', 'count']).reset_index()
    motoristas_fraude['taxa'] = (motoristas_fraude['sum'] / motoristas_fraude['count'] * 100).round(2)
    motoristas_fraude = motoristas_fraude.sort_values('sum', ascending=False).head(10)
    
    fig = px.bar(
        motoristas_fraude,
        y='nome',
        x='sum',
        orientation='h',
        title='Top 10 Motoristas com Mais Fraudes',
        labels={'sum': 'Número de Fraudes', 'nome': 'Motorista'},
        color='taxa',
        color_continuous_scale='Reds',
        text='sum'
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Relação entre avaliação e fraudes
    fig = px.scatter(
        df_motoristas,
        x='avaliacao_media',
        y='historico_fraudes',
        size='total_viagens',
        hover_data=['nome'],
        title='Relação: Avaliação vs Histórico de Fraudes',
        labels={
            'avaliacao_media': 'Avaliação Média',
            'historico_fraudes': 'Histórico de Fraudes',
            'total_viagens': 'Total de Viagens'
        },
        color='historico_fraudes',
        color_continuous_scale='Reds'
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

st.header("⚙️ Análise Operacional")

col1, col2, col3 = st.columns(3)

with col1:
    # Distribuição de paradas não previstas
    fig = px.histogram(
        df,
        x='paradas_nao_previstas',
        color='fraude',
        title='Paradas Não Previstas',
        labels={'paradas_nao_previstas': 'Número de Paradas', 'count': 'Frequência'},
        color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
        barmode='group'
    )
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Alterações de rota
    rota_fraude = df.groupby(['rota_alterada', 'fraude']).size().reset_index(name='count')
    fig = px.bar(
        rota_fraude,
        x='rota_alterada',
        y='count',
        color='fraude',
        title='Alterações de Rota vs Fraude',
        labels={'rota_alterada': 'Rota Alterada', 'count': 'Frequência'},
        color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
        barmode='group',
        text='count'
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

with col3:
    # Perda de peso
    df['perda_peso_pct'] = ((df['peso_saida_kg'] - df['peso_chegada_kg']) / df['peso_saida_kg'] * 100)
    fig = px.box(
        df,
        x='fraude',
        y='perda_peso_pct',
        color='fraude',
        title='Distribuição de Perda de Peso',
        labels={'fraude': 'Fraude', 'perda_peso_pct': 'Perda de Peso (%)'},
        color_discrete_map={0: '#2ecc71', 1: '#e74c3c'}
    )
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

# ==================== ANÁLISE DE COMBUSTÍVEL ====================
st.header("⛽ Análise de Combustível")

df['excesso_combustivel_pct'] = ((df['combustivel_real_l'] - df['combustivel_previsto_l']) / df['combustivel_previsto_l'] * 100)

col1, col2 = st.columns(2)

with col1:
    fig = px.box(
        df,
        x='fraude',
        y='excesso_combustivel_pct',
        color='fraude',
        title='Excesso de Combustível: Normal vs Fraude',
        labels={'fraude': 'Tipo', 'excesso_combustivel_pct': 'Excesso de Combustível (%)'},
        color_discrete_map={0: '#2ecc71', 1: '#e74c3c'}
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.scatter(
        df,
        x='distancia_km',
        y='combustivel_real_l',
        color='fraude',
        title='Relação: Distância vs Consumo de Combustível',
        labels={
            'distancia_km': 'Distância (km)',
            'combustivel_real_l': 'Combustível Real (L)',
            'fraude': 'Fraude'
        },
        color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
        opacity=0.6
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# ==================== TABELA DE MOTORISTAS DE RISCO ====================
st.header("⚠️ Motoristas de Alto Risco")

motoristas_risco = df.groupby(['nome', 'id_motorista']).agg({
    'fraude': ['sum', 'count'],
    'avaliacao_media': 'first',
    'historico_fraudes': 'first',
    'tempo_empresa_anos': 'first'
}).reset_index()

motoristas_risco.columns = ['Nome', 'ID', 'Fraudes', 'Total Viagens', 'Avaliação', 'Histórico Fraudes', 'Tempo Empresa']
motoristas_risco['Taxa Fraude (%)'] = (motoristas_risco['Fraudes'] / motoristas_risco['Total Viagens'] * 100).round(2)
motoristas_risco = motoristas_risco[motoristas_risco['Taxa Fraude (%)'] > 5].sort_values('Taxa Fraude (%)', ascending=False)

if len(motoristas_risco) > 0:
    st.dataframe(
        motoristas_risco[['Nome', 'Fraudes', 'Total Viagens', 'Taxa Fraude (%)', 'Avaliação', 'Histórico Fraudes', 'Tempo Empresa']],
        use_container_width=True,
        height=300
    )
else:
    st.info("Nenhum motorista com taxa de fraude acima de 5%")

# ==================== INSIGHTS ====================
st.header("💡 Principais Insights")

col1, col2, col3 = st.columns(3)

with col1:
    st.info(f"""
    **Taxa de Fraude Geral**
    
    {fraud_stats['taxa_fraude']:.2f}% das viagens apresentam indícios de fraude.
    Isso representa {fraud_stats['total_fraudes']} casos em {fraud_stats['total_viagens']} viagens.
    """)

with col2:
    avg_paradas_fraud = df[df['fraude'] == 1]['paradas_nao_previstas'].mean()
    avg_paradas_normal = df[df['fraude'] == 0]['paradas_nao_previstas'].mean()
    st.warning(f"""
    **Paradas Não Previstas**
    
    Viagens com fraude têm em média {avg_paradas_fraud:.1f} paradas não previstas,
    enquanto viagens normais têm {avg_paradas_normal:.1f}.
    """)

with col3:
    rota_alterada_fraud = (df[df['fraude'] == 1]['rota_alterada'].sum() / len(df[df['fraude'] == 1]) * 100)
    st.error(f"""
    **Alterações de Rota**
    
    {rota_alterada_fraud:.1f}% das viagens com fraude tiveram alteração de rota,
    um forte indicador de comportamento suspeito.
    """)

# Footer
st.markdown("---")
st.caption("Dashboard desenvolvido com Streamlit • Dados atualizados em tempo real")
