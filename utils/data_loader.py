import pandas as pd
import streamlit as st
from pathlib import Path

# Diretório base do projeto
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"

# Funções para carregar os dados CSV
@st.cache_data
def load_motoristas():
    """Carrega dados dos motoristas"""
    df = pd.read_csv(DATA_DIR / "motoristas.csv")
    return df
@st.cache_data
def load_veiculos():
    """Carrega dados dos veículos"""
    df = pd.read_csv(DATA_DIR / "veiculos.csv")
    return df
@st.cache_data
def load_viagens():
    """Carrega dados das viagens"""
    df = pd.read_csv(DATA_DIR / "viagens.csv")
    df['data_saida'] = pd.to_datetime(df['data_saida'], format = 'mixed')
    df['data_chegada'] = pd.to_datetime(df['data_chegada'], format = 'mixed')
    return df
@st.cache_data
def load_operacoes():
    """Carrega dados das operações de viagem"""
    df = pd.read_csv(DATA_DIR / "operacoes_viagem.csv")
    return df

# Função para carregar todos os dados de uma vez
@st.cache_data
def load_all_data():
    df_motoristas = load_motoristas()
    df_veiculos = load_veiculos()
    df_viagens = load_viagens()
    df_operacoes = load_operacoes()
    
    # O merge trará a coluna 'fraude' do df_operacoes
    df = df_viagens.merge(df_motoristas, on='id_motorista', how='left')
    df = df.merge(df_veiculos, on='id_veiculo', how='left')
    df = df.merge(df_operacoes, on='id_viagem', how='left')
    
    # Caso o CSV de logística geral seja usado e tenha 'is_fraude', 
    # padronize para 'fraude'
    if 'is_fraude' in df.columns and 'fraude' not in df.columns:
        df = df.rename(columns={'is_fraude': 'fraude'})
        
    return df


@st.cache_data
def get_fraud_statistics(df):
    """
    Calcula estatísticas sobre fraudes
    
    Args:
        df: DataFrame com dados completos
        
    Returns:
        Dict com estatísticas de fraude
    """
    total_viagens = len(df)
    total_fraudes = df['fraude'].sum()
    taxa_fraude = (total_fraudes / total_viagens) * 100
    
    # Fraudes por motorista
    fraudes_motorista = df.groupby('nome')['fraude'].agg(['sum', 'count'])
    fraudes_motorista['taxa'] = (fraudes_motorista['sum'] / fraudes_motorista['count'] * 100)
    motoristas_risco = fraudes_motorista[fraudes_motorista['taxa'] > 10].sort_values('taxa', ascending=False)
    
    # Fraudes por tipo de veículo
    fraudes_veiculo = df.groupby('tipo_veiculo')['fraude'].agg(['sum', 'count', 'mean'])
    
    stats = {
        'total_viagens': total_viagens,
        'total_fraudes': int(total_fraudes),
        'taxa_fraude': round(taxa_fraude, 2),
        'motoristas_risco': motoristas_risco,
        'fraudes_veiculo': fraudes_veiculo,
        'valor_perdido': df[df['fraude'] == 1]['valor_frete'].sum()
    }
    
    return stats


@st.cache_data
def get_operational_metrics(df):
    """
    Calcula métricas operacionais
    
    Args:
        df: DataFrame com dados completos
        
    Returns:
        Dict com métricas operacionais
    """
    metrics = {
        'distancia_total': df['distancia_km'].sum(),
        'distancia_media': df['distancia_km'].mean(),
        'tempo_medio_real': df['tempo_real_horas'].mean(),
        'tempo_medio_previsto': df['tempo_previsto_horas'].mean(),
        'valor_total_fretes': df['valor_frete'].sum(),
        'valor_medio_frete': df['valor_frete'].mean(),
        'total_motoristas': df['id_motorista'].nunique(),
        'total_veiculos': df['id_veiculo'].nunique(),
    }
    
    return metrics


def get_date_range(df):
    """
    Retorna o intervalo de datas do dataset
    
    Args:
        df: DataFrame com coluna data_saida
        
    Returns:
        tuple: (data_inicial, data_final)
    """
    return df['data_saida'].min(), df['data_saida'].max()
