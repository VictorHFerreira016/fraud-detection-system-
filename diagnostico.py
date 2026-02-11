"""
Script de Diagnóstico Completo para Identificar Data Leakage
Execute este script para analisar detalhadamente os dados e o modelo
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Adicionar path do projeto
sys.path.append(str(Path.cwd()))

from utils.data_loader import load_all_data
from utils.feature_engineering import create_features, get_model_features

def check_data_quality():
    """Verifica qualidade e possíveis problemas nos dados"""
    
    print("=" * 80)
    print("🔍 DIAGNÓSTICO COMPLETO - DETECÇÃO DE DATA LEAKAGE")
    print("=" * 80)
    print()
    
    # Carregar dados
    print("📊 Carregando dados...")
    df = load_all_data()
    print(f"   ✅ {len(df)} registros carregados")
    print()
    
    # Informações básicas
    print("=" * 80)
    print("1️⃣ ANÁLISE BÁSICA DOS DADOS")
    print("=" * 80)
    
    print(f"Total de registros: {len(df)}")
    print(f"Total de fraudes: {df['fraude'].sum()} ({df['fraude'].mean()*100:.2f}%)")
    print(f"Total de colunas: {len(df.columns)}")
    print()
    
    print("Colunas disponíveis:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i:2d}. {col}")
    print()
    
    # Verificar correlação com o target
    print("=" * 80)
    print("2️⃣ CORRELAÇÃO COM O TARGET (FRAUDE)")
    print("=" * 80)
    
    # Selecionar apenas colunas numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corrwith(df['fraude']).abs().sort_values(ascending=False)
    
    print("\n⚠️  ATENÇÃO: Correlações muito altas (>0.9) podem indicar data leakage!\n")
    
    for col, corr in correlations.head(20).items():
        if col != 'fraude':
            emoji = "🚨" if corr > 0.9 else "⚠️ " if corr > 0.7 else "✅"
            print(f"{emoji} {col:30s}: {corr:.4f}")
    
    print()
    
    # Verificar features derivadas
    print("=" * 80)
    print("3️⃣ ANÁLISE DE FEATURES CALCULADAS")
    print("=" * 80)
    
    df_features = create_features(df)
    feature_cols = get_model_features()
    
    print(f"\nTotal de features para o modelo: {len(feature_cols)}")
    print("\nFeatures usadas:")
    for i, feat in enumerate(feature_cols, 1):
        print(f"   {i:2d}. {feat}")
    
    print()
    
    # Estatísticas por classe
    print("=" * 80)
    print("4️⃣ ESTATÍSTICAS POR CLASSE (NORMAL vs FRAUDE)")
    print("=" * 80)
    print()
    
    for feat in feature_cols[:10]:  # Primeiras 10 features
        if feat in df_features.columns:
            normal_mean = df_features[df_features['fraude'] == 0][feat].mean()
            fraud_mean = df_features[df_features['fraude'] == 1][feat].mean()
            
            diff_pct = abs(fraud_mean - normal_mean) / (normal_mean + 1e-10) * 100
            
            emoji = "🚨" if diff_pct > 1000 else "⚠️ " if diff_pct > 500 else "✅"
            
            print(f"{emoji} {feat:30s}")
            print(f"   Normal: {normal_mean:10.2f} | Fraude: {fraud_mean:10.2f} | Diff: {diff_pct:6.1f}%")
    
    print()
    
    # Verificar valores suspeitos
    print("=" * 80)
    print("5️⃣ VERIFICAÇÃO DE VALORES SUSPEITOS")
    print("=" * 80)
    print()
    
    # Verificar se há features que separam perfeitamente as classes
    print("🔍 Procurando features que separam perfeitamente as classes...")
    print()
    
    perfect_separators = []
    for feat in feature_cols:
        if feat in df_features.columns:
            # Verificar se há overlap entre classes
            normal_values = set(df_features[df_features['fraude'] == 0][feat].dropna().unique())
            fraud_values = set(df_features[df_features['fraude'] == 1][feat].dropna().unique())
            
            overlap = len(normal_values & fraud_values)
            
            if overlap == 0 and len(normal_values) > 0 and len(fraud_values) > 0:
                perfect_separators.append(feat)
                print(f"🚨 ALERTA: '{feat}' separa PERFEITAMENTE as classes!")
                print(f"   - Valores normais únicos: {len(normal_values)}")
                print(f"   - Valores fraude únicos: {len(fraud_values)}")
                print(f"   - Overlap: 0 (PROBLEMA!)")
                print()
    
    if not perfect_separators:
        print("✅ Nenhuma feature separa perfeitamente as classes")
    
    print()
    
    # Verificar tamanho do dataset
    print("=" * 80)
    print("6️⃣ ANÁLISE DE TAMANHO DO DATASET")
    print("=" * 80)
    print()
    
    total = len(df)
    frauds = df['fraude'].sum()
    test_size = int(total * 0.2)
    test_frauds = int(frauds * 0.2)
    
    print(f"📊 Tamanho do dataset: {total}")
    print(f"   Total de fraudes: {frauds} ({frauds/total*100:.2f}%)")
    print(f"   Teste (20%): {test_size} amostras")
    print(f"   Fraudes no teste: ~{test_frauds} amostras")
    print()
    
    if test_frauds < 20:
        print("⚠️  AVISO: Conjunto de teste com poucas fraudes!")
        print("   Com menos de 20 fraudes no teste, é fácil ter 100% por acaso.")
        print("   Considere:")
        print("   - Aumentar o dataset")
        print("   - Usar test_size maior (30-40%)")
        print("   - Usar stratified K-fold cross-validation")
    else:
        print("✅ Tamanho adequado de fraudes no conjunto de teste")
    
    print()
    
    # Mostrar primeiras linhas
    print("=" * 80)
    print("7️⃣ AMOSTRA DOS DADOS (Primeiras 5 fraudes)")
    print("=" * 80)
    print()
    
    fraud_sample = df[df['fraude'] == 1].head(5)
    
    # Mostrar colunas mais importantes
    important_cols = ['fraude', 'peso_saida_kg', 'peso_chegada_kg', 
                      'combustivel_previsto_l', 'combustivel_real_l',
                      'paradas_nao_previstas', 'rota_alterada', 
                      'historico_fraudes', 'avaliacao_media']
    
    available_cols = [col for col in important_cols if col in df.columns]
    
    print(fraud_sample[available_cols].to_string())
    print()
    
    # Verificar se há IDs ou timestamps
    print("=" * 80)
    print("8️⃣ VERIFICAÇÃO DE COLUNAS PROBLEMÁTICAS")
    print("=" * 80)
    print()
    
    print("🔍 Procurando colunas que podem causar data leakage...")
    print()
    
    problematic_patterns = {
        'id': ['id_', '_id', 'identificador'],
        'timestamp': ['data_', 'timestamp', 'datetime', '_at'],
        'target_related': ['fraude', 'fraud', 'anomalia', 'suspeito']
    }
    
    for pattern_type, patterns in problematic_patterns.items():
        found = []
        for col in df.columns:
            if any(p in col.lower() for p in patterns):
                if col != 'fraude':  # Ignorar o target
                    found.append(col)
        
        if found:
            if pattern_type == 'target_related':
                print(f"🚨 Colunas relacionadas ao target encontradas:")
            else:
                print(f"⚠️  Colunas do tipo '{pattern_type}' encontradas:")
            
            for col in found:
                print(f"   - {col}")
                
                # Verificar se está nas features do modelo
                if col in feature_cols:
                    print(f"     ⚠️  ESTÁ SENDO USADA NO MODELO!")
        print()
    
    # Verificar missing values
    print("=" * 80)
    print("9️⃣ ANÁLISE DE VALORES FALTANTES")
    print("=" * 80)
    print()
    
    missing = df[feature_cols].isnull().sum()
    missing_pct = (missing / len(df) * 100)
    
    if missing.sum() == 0:
        print("✅ Nenhum valor faltante nas features do modelo")
    else:
        print("⚠️  Features com valores faltantes:")
        for feat, count in missing[missing > 0].items():
            print(f"   {feat:30s}: {count:4d} ({missing_pct[feat]:5.2f}%)")
    
    print()
    
    # Recomendações finais
    print("=" * 80)
    print("🎯 RECOMENDAÇÕES")
    print("=" * 80)
    print()
    
    issues_found = []
    
    # Verificar correlações altas
    high_corr_features = correlations[correlations > 0.9].index.tolist()
    if len(high_corr_features) > 1:  # Mais que só 'fraude'
        issues_found.append("Correlações muito altas com o target")
    
    # Verificar separadores perfeitos
    if perfect_separators:
        issues_found.append("Features que separam perfeitamente as classes")
    
    # Verificar tamanho do dataset
    if test_frauds < 20:
        issues_found.append("Dataset muito pequeno")
    
    if issues_found:
        print("⚠️  PROBLEMAS IDENTIFICADOS:")
        for i, issue in enumerate(issues_found, 1):
            print(f"   {i}. {issue}")
        print()
        print("💡 AÇÕES SUGERIDAS:")
        
        if "Correlações muito altas" in str(issues_found):
            print("   • Remova features com correlação > 0.9 com o target")
        
        if "Features que separam perfeitamente" in str(issues_found):
            print("   • Investigue as features que separam perfeitamente as classes")
            print("   • Elas podem estar vazando informação do target")
        
        if "Dataset muito pequeno" in str(issues_found):
            print("   • Colete mais dados (ideal: >100 fraudes)")
            print("   • Use test_size=0.3 ou 0.4 para ter mais fraudes no teste")
            print("   • Use stratified K-fold cross-validation (5-10 folds)")
    else:
        print("✅ Nenhum problema crítico identificado!")
        print()
        print("💡 MAS ainda está dando 100%? Possíveis causas:")
        print("   1. Dataset muito fácil de classificar (padrões muito óbvios)")
        print("   2. Dados sintéticos com padrões artificiais")
        print("   3. Conjunto de teste muito pequeno (variância alta)")
        print()
        print("   Tente:")
        print("   • Aumentar test_size para 30-40%")
        print("   • Adicionar ruído aos dados")
        print("   • Usar cross-validation para validação mais robusta")
    
    print()
    print("=" * 80)
    print("✅ DIAGNÓSTICO COMPLETO")
    print("=" * 80)
    
    return df, df_features, feature_cols

if __name__ == "__main__":
    try:
        df, df_features, feature_cols = check_data_quality()
        
        print("\n💾 Salvando relatório detalhado...")
        
        # Salvar estatísticas em CSV
        stats = []
        for feat in feature_cols:
            if feat in df_features.columns:
                stats.append({
                    'feature': feat,
                    'normal_mean': df_features[df_features['fraude'] == 0][feat].mean(),
                    'fraud_mean': df_features[df_features['fraude'] == 1][feat].mean(),
                    'normal_std': df_features[df_features['fraude'] == 0][feat].std(),
                    'fraud_std': df_features[df_features['fraude'] == 1][feat].std(),
                    'correlation': df_features[feat].corr(df_features['fraude'])
                })
        
        df_stats = pd.DataFrame(stats)
        df_stats.to_csv('diagnostico_features.csv', index=False)
        print("   ✅ Relatório salvo em: diagnostico_features.csv")
        
    except Exception as e:
        print(f"\n❌ ERRO: {e}")
        import traceback
        traceback.print_exc()