import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def create_features(df):
    """
    Cria features para o modelo de ML - CORRIGIDO (sem data leakage)
    
    Args:
        df: DataFrame com dados completos
        
    Returns:
        DataFrame com features criadas
    """
    df_features = df.copy()
    
    # Features de peso
    df_features['perda_peso_kg'] = df_features['peso_saida_kg'] - df_features['peso_chegada_kg']
    df_features['perda_peso_pct'] = (df_features['perda_peso_kg'] / df_features['peso_saida_kg']) * 100
    
    # Features de combustível
    df_features['excesso_combustivel_l'] = df_features['combustivel_real_l'] - df_features['combustivel_previsto_l']
    df_features['excesso_combustivel_pct'] = (df_features['excesso_combustivel_l'] / df_features['combustivel_previsto_l']) * 100
    
    # Features de tempo
    df_features['diferenca_tempo_h'] = df_features['tempo_real_horas'] - df_features['tempo_previsto_horas']
    df_features['diferenca_tempo_pct'] = (df_features['diferenca_tempo_h'] / df_features['tempo_previsto_horas']) * 100
    
    # Features de eficiência
    df_features['velocidade_media_kmh'] = df_features['distancia_km'] / df_features['tempo_real_horas']
    df_features['consumo_por_km'] = df_features['combustivel_real_l'] / df_features['distancia_km']
    
    # ⚠️ REMOVIDO - Esta feature causava data leakage:
    # df_features['taxa_fraude_motorista'] = df_features.groupby('id_motorista')['fraude'].transform('mean')
    # Isso estava usando o target 'fraude' para criar uma feature!
    
    # Features de contagem (sem usar target)
    df_features['viagens_motorista'] = df_features.groupby('id_motorista')['id_viagem'].transform('count')
    
    # Features categóricas
    df_features['paradas_alta'] = (df_features['paradas_nao_previstas'] >= 2).astype(int)
    df_features['avaliacao_baixa'] = (df_features['avaliacao_media'] < 4.0).astype(int)
    df_features['historico_fraude_positivo'] = (df_features['historico_fraudes'] > 0).astype(int)
    
    # Features de interação
    df_features['risco_combinado'] = (
        df_features['paradas_nao_previstas'] * 
        (1 + df_features['historico_fraudes'])
    )
    
    # Tratar infinitos e NaN
    df_features.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    return df_features


def get_model_features():
    """
    Retorna lista de features para o modelo
    
    Returns:
        list: Lista com nomes das features
    """
    return [
        'perda_peso_pct',
        'excesso_combustivel_pct',
        'paradas_nao_previstas',
        # 'rota_alterada',
        # historico_fraudes',
        'avaliacao_media',
        'tempo_empresa_anos',
        'diferenca_tempo_pct',
        'velocidade_media_kmh',
        'consumo_por_km',
        'paradas_alta',
        'avaliacao_baixa',
        'historico_fraude_positivo',
        'risco_combinado',
        'capacidade_kg',
        'idade'
    ]


def prepare_data_for_training(df, target='fraude'):
    """
    Prepara dados para treino do modelo - CORRIGIDO (sem normalizar antes do split)
    
    Args:
        df: DataFrame com features criadas
        target: Nome da coluna target
        
    Returns:
        tuple: (X, y, feature_names) - SEM SCALER!
    """
    # Criar features
    df_processed = create_features(df)
    
    # Selecionar features
    feature_cols = get_model_features()
    
    # Remover linhas com NaN nas features importantes
    df_processed = df_processed.dropna(subset=feature_cols + [target])
    
    X = df_processed[feature_cols]
    y = df_processed[target]
    
    # ⚠️ REMOVIDO - Não normalizamos mais aqui!
    # A normalização será feita APÓS o split train/test para evitar data leakage
    
    print(f"✅ Dados preparados:")
    print(f"   - {len(X)} amostras")
    print(f"   - {len(feature_cols)} features")
    print(f"   - Distribuição: Normal={( y == 0).sum()}, Fraude={(y == 1).sum()}")
    print(f"   - Taxa de fraude: {(y == 1).sum() / len(y) * 100:.2f}%")
    
    return X, y, feature_cols


def analyze_feature_importance(model, feature_names) -> pd.DataFrame | None:
    """
    Analisa importância das features
    
    Args:
        model: Modelo treinado
        feature_names: Lista com nomes das features
        
    Returns:
        DataFrame com importância das features
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        return None
    
    df_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    return df_importance


def create_risk_score(df_features, model, scaler):
    """
    Cria score de risco para cada viagem
    
    Args:
        df_features: DataFrame com features
        model: Modelo treinado
        scaler: Scaler para normalização
        
    Returns:
        DataFrame com scores de risco
    """
    feature_cols = get_model_features()
    
    # Preparar dados
    X = df_features[feature_cols].fillna(0)
    X_scaled = scaler.transform(X)
    
    # Prever probabilidades
    if hasattr(model, 'predict_proba'):
        risk_scores = model.predict_proba(X_scaled)[:, 1]
    else:
        risk_scores = model.predict(X_scaled)
    
    df_risk = df_features.copy()
    df_risk['risk_score'] = risk_scores
    df_risk['risk_level'] = pd.cut(
        risk_scores, 
        bins=[0, 0.3, 0.6, 1.0], 
        labels=['Baixo', 'Médio', 'Alto']
    )
    
    return df_risk


def get_anomaly_patterns(df: pd.DataFrame):
    """
    Identifica padrões de anomalia nos dados
    
    Args:
        df: DataFrame com dados completos
        
    Returns:
        Dict com padrões identificados
    """
    patterns = {}
    
    # Padrão 1: Perda excessiva de peso
    patterns['peso_excessivo'] = df[
        ((df['peso_saida_kg'] - df['peso_chegada_kg']) / df['peso_saida_kg'] * 100) > 15
    ]
    
    # Padrão 2: Consumo muito acima do previsto
    patterns['combustivel_excessivo'] = df[
        ((df['combustivel_real_l'] - df['combustivel_previsto_l']) / df['combustivel_previsto_l'] * 100) > 30
    ]
    
    # Padrão 3: Múltiplas paradas + rota alterada
    patterns['rota_suspeita'] = df[
        (df['paradas_nao_previstas'] >= 3) & (df['rota_alterada'] == 1)
    ]
    
    # Padrão 4: Motorista com histórico + comportamento suspeito
    patterns['motorista_risco'] = df[
        (df['historico_fraudes'] > 0) & 
        (df['rota_alterada'] == 1)
    ]
    
    return patterns