"""
Página de Previsões e Modelos de ML - VERSÃO CORRIGIDA
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Adicionar diretório raiz ao path
sys.path.append(str(Path(__file__).parent.parent))

from utils.data_loader import load_all_data
from utils.feature_engineering import (
    create_features, 
    get_model_features, 
    prepare_data_for_training,
    analyze_feature_importance
)
from utils.ml_models import (
    train_and_evaluate_all_models,
    save_model,
    load_model,
    predict_fraud
)

# Configuração da página
st.set_page_config(page_title="Previsões", page_icon="🎯", layout="wide")

# Título
st.title("🎯 Sistema de Previsão de Fraudes")
st.markdown("Treinamento de modelos e previsões em tempo real")

# Tabs principais
tab1, tab2, tab3 = st.tabs(["🤖 Treinar Modelo", "📊 Avaliar Performance", "🔮 Fazer Previsão"])

# ==================== TAB 1: TREINAR MODELO ====================
with tab1:
    st.header("Treinamento de Modelos de Machine Learning")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 📋 Configurações de Treinamento
        
        Este sistema treina **3 modelos diferentes** e compara suas performances:
        - **Random Forest**: Ensemble de árvores de decisão
        - **XGBoost**: Gradient boosting otimizado
        - **LightGBM**: Gradient boosting leve e eficiente
        
        ⚠️ **Correções implementadas:**
        - ✅ Normalização aplicada APÓS split train/test
        - ✅ Removido data leakage de features
        - ✅ Scaler fit apenas nos dados de treino
        """)
    
    with col2:
        use_smote = st.checkbox("Usar SMOTE para balanceamento", value=False, 
                                help="SMOTE cria amostras sintéticas da classe minoritária")
        test_size = st.slider("Tamanho do conjunto de teste (%)", 10, 40, 20) / 100
    
    if st.button("🚀 Treinar Modelos", type="primary", use_container_width=True):
        with st.spinner("Carregando e processando dados..."):
            # Carregar dados
            df = load_all_data()
            
            # Preparar dados (SEM normalizar ainda!)
            X, y, feature_names = prepare_data_for_training(df)
            
            st.info(f"✅ Dados preparados: {len(X)} amostras, {len(feature_names)} features")
        
        with st.spinner("Treinando modelos... Isso pode levar alguns minutos."):
            # Treinar modelos (normalização será feita internamente)
            results, X_test, y_test, scaler = train_and_evaluate_all_models(
                X, y, 
                test_size=test_size, 
                use_smote=use_smote
            )
            
            # Salvar no session state
            st.session_state['models'] = results
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test
            st.session_state['feature_names'] = feature_names
            st.session_state['scaler'] = scaler
            
        st.success("✅ Modelos treinados com sucesso!")
        
        # Mostrar comparação de modelos
        st.subheader("📊 Comparação de Modelos")
        
        comparison_data = []
        for name, result in results.items():
            eval_metrics = result['evaluation']
            comparison_data.append({
                'Modelo': name,
                'Accuracy': f"{eval_metrics['accuracy']:.4f}",
                'Precision': f"{eval_metrics['precision']:.4f}",
                'Recall': f"{eval_metrics['recall']:.4f}",
                'F1-Score': f"{eval_metrics['f1_score']:.4f}",
                'ROC-AUC': f"{eval_metrics['roc_auc']:.4f}" if eval_metrics['roc_auc'] else 'N/A'
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        st.dataframe(df_comparison, use_container_width=True)
        
        # Verificar se os resultados são suspeitos
        avg_f1 = np.mean([results[name]['evaluation']['f1_score'] for name in results.keys()])
        if avg_f1 > 0.99:
            st.warning("""
            ⚠️ **ATENÇÃO**: Os resultados estão próximos de 100% de acurácia.
            
            Isso pode indicar:
            1. Dataset muito pequeno de teste
            2. Problema ainda não completamente resolvido
            3. Dataset muito fácil de classificar
            
            Verifique se o dataset tem dados suficientes e variados.
            """)
        
        # Gráfico de comparação
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        fig = go.Figure()
        
        for name in results.keys():
            values = [results[name]['evaluation'][m.lower().replace('-', '_')] for m in metrics]
            fig.add_trace(go.Bar(name=name, x=metrics, y=values, text=[f'{v:.3f}' for v in values], textposition='outside'))
        
        fig.update_layout(
            title='Comparação de Métricas entre Modelos',
            xaxis_title='Métricas',
            yaxis_title='Score',
            barmode='group',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Salvar melhor modelo
        best_model_name = max(results.items(), key=lambda x: x[1]['evaluation']['f1_score'])[0]
        best_model = results[best_model_name]['model']
        
        st.info(f"🏆 Melhor modelo: **{best_model_name}** (F1-Score: {results[best_model_name]['evaluation']['f1_score']:.4f})")
        
        if st.button("💾 Salvar Melhor Modelo"):
            model_path, scaler_path, success = save_model(best_model, scaler)
            
            if success:
                st.success(f"""
                ✅ Modelo salvo com sucesso!
                
                - Modelo: `{model_path}`
                - Scaler: `{scaler_path}`
                """)
            else:
                st.error("❌ Erro ao salvar modelo. Verifique as permissões do diretório.")

# ==================== TAB 2: AVALIAR PERFORMANCE ====================
with tab2:
    st.header("Avaliação Detalhada de Performance")
    
    if 'models' not in st.session_state:
        st.warning("⚠️ Por favor, treine os modelos primeiro na aba 'Treinar Modelo'")
    else:
        results = st.session_state['models']
        X_test = st.session_state['X_test']
        y_test = st.session_state['y_test']
        feature_names = st.session_state['feature_names']
        
        # Seleção de modelo
        model_name = st.selectbox("Selecione o modelo para análise", list(results.keys()))
        
        model_result = results[model_name]
        model = model_result['model']
        eval_metrics = model_result['evaluation']
        
        # Métricas principais
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{eval_metrics['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{eval_metrics['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{eval_metrics['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{eval_metrics['f1_score']:.4f}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Matriz de Confusão
            st.subheader("Matriz de Confusão")
            
            cm = eval_metrics['confusion_matrix']
            
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predito: Normal', 'Predito: Fraude'],
                y=['Real: Normal', 'Real: Fraude'],
                text=cm,
                texttemplate='%{text}',
                colorscale='Blues',
                showscale=False
            ))
            
            fig.update_layout(
                title='Matriz de Confusão',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Interpretação
            tn, fp, fn, tp = cm.ravel()
            st.markdown(f"""
            **Interpretação:**
            - ✅ Verdadeiros Negativos (TN): {tn}
            - ❌ Falsos Positivos (FP): {fp}
            - ❌ Falsos Negativos (FN): {fn}
            - ✅ Verdadeiros Positivos (TP): {tp}
            """)
        
        with col2:
            # Curva ROC
            st.subheader("Curva ROC")
            
            if eval_metrics['roc_curve'][0] is not None:
                fpr, tpr, _ = eval_metrics['roc_curve']
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    mode='lines',
                    name=f'ROC (AUC = {eval_metrics["roc_auc"]:.3f})',
                    line=dict(color='#e74c3c', width=3)
                ))
                fig.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Baseline',
                    line=dict(color='gray', dash='dash')
                ))
                
                fig.update_layout(
                    title='Curva ROC',
                    xaxis_title='Taxa de Falsos Positivos',
                    yaxis_title='Taxa de Verdadeiros Positivos',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Curva ROC não disponível para este modelo")
        
        # Importância das Features
        st.subheader("📊 Importância das Features")
        
        feature_importance = analyze_feature_importance(model, feature_names)
        
        if feature_importance is not None:
            fig = px.bar(
                feature_importance.head(15),
                x='importance',
                y='feature',
                orientation='h',
                title='Top 15 Features Mais Importantes',
                labels={'importance': 'Importância', 'feature': 'Feature'},
                color='importance',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Tabela de importância
            with st.expander("📋 Ver tabela completa de importância"):
                st.dataframe(feature_importance, use_container_width=True)
        else:
            st.info("Análise de importância não disponível para este modelo")
        
        # Classification Report
        st.subheader("📈 Relatório de Classificação")
        
        report = eval_metrics['classification_report']
        
        report_data = []
        for label, metrics in report.items():
            if label not in ['accuracy', 'macro avg', 'weighted avg']:
                report_data.append({
                    'Classe': 'Normal' if label == '0' else 'Fraude',
                    'Precision': f"{metrics['precision']:.4f}",
                    'Recall': f"{metrics['recall']:.4f}",
                    'F1-Score': f"{metrics['f1-score']:.4f}",
                    'Support': int(metrics['support'])
                })
        
        st.dataframe(pd.DataFrame(report_data), use_container_width=True)

# ==================== TAB 3: FAZER PREVISÃO ====================
with tab3:
    st.header("Previsão de Fraude em Tempo Real")
    
    # Tentar carregar modelo salvo
    model, scaler = load_model()
    
    if model is None:
        st.warning("⚠️ Nenhum modelo salvo encontrado. Por favor, treine e salve um modelo primeiro.")
        st.info("💡 Vá para a aba 'Treinar Modelo' para criar um modelo.")
    else:
        st.success("✅ Modelo carregado com sucesso!")
        
        st.markdown("### 🔍 Insira os dados da viagem para previsão")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Dados de Peso**")
            peso_saida = st.number_input("Peso de Saída (kg)", min_value=0.0, max_value=20000.0, value=5000.0)
            peso_chegada = st.number_input("Peso de Chegada (kg)", min_value=0.0, max_value=20000.0, value=4950.0)
            perda_peso_pct = ((peso_saida - peso_chegada) / peso_saida * 100) if peso_saida > 0 else 0
            st.metric("Perda de Peso (%)", f"{perda_peso_pct:.2f}%")
        
        with col2:
            st.markdown("**Dados de Combustível**")
            combustivel_previsto = st.number_input("Combustível Previsto (L)", min_value=0.0, max_value=1000.0, value=150.0)
            combustivel_real = st.number_input("Combustível Real (L)", min_value=0.0, max_value=1000.0, value=170.0)
            excesso_combustivel_pct = ((combustivel_real - combustivel_previsto) / combustivel_previsto * 100) if combustivel_previsto > 0 else 0
            st.metric("Excesso de Combustível (%)", f"{excesso_combustivel_pct:.2f}%")
        
        with col3:
            st.markdown("**Dados Operacionais**")
            paradas_nao_previstas = st.number_input("Paradas Não Previstas", min_value=0, max_value=10, value=0)
            rota_alterada = st.selectbox("Rota Alterada?", [0, 1], format_func=lambda x: "Não" if x == 0 else "Sim")
            historico_fraudes = st.number_input("Histórico de Fraudes do Motorista", min_value=0, max_value=10, value=0)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Dados do Motorista**")
            avaliacao_media = st.slider("Avaliação Média", min_value=1.0, max_value=5.0, value=4.0, step=0.1)
            tempo_empresa_anos = st.number_input("Tempo de Empresa (anos)", min_value=0.0, max_value=30.0, value=5.0, step=0.5)
            idade = st.number_input("Idade do Motorista", min_value=18, max_value=70, value=35)
        
        with col2:
            st.markdown("**Dados de Tempo**")
            tempo_previsto = st.number_input("Tempo Previsto (h)", min_value=0.0, max_value=100.0, value=8.0)
            tempo_real = st.number_input("Tempo Real (h)", min_value=0.0, max_value=100.0, value=8.5)
            diferenca_tempo_pct = ((tempo_real - tempo_previsto) / tempo_previsto * 100) if tempo_previsto > 0 else 0
            st.metric("Diferença de Tempo (%)", f"{diferenca_tempo_pct:.2f}%")
        
        with col3:
            st.markdown("**Dados do Veículo**")
            distancia_km = st.number_input("Distância (km)", min_value=0.0, max_value=3000.0, value=500.0)
            capacidade_kg = st.number_input("Capacidade do Veículo (kg)", min_value=1000, max_value=20000, value=8000, step=1000)
            velocidade_media_kmh = distancia_km / tempo_real if tempo_real > 0 else 0
            consumo_por_km = combustivel_real / distancia_km if distancia_km > 0 else 0
        
        # Calcular features adicionais
        paradas_alta = 1 if paradas_nao_previstas >= 2 else 0
        avaliacao_baixa = 1 if avaliacao_media < 4.0 else 0
        historico_fraude_positivo = 1 if historico_fraudes > 0 else 0
        risco_combinado = rota_alterada * paradas_nao_previstas * (1 + historico_fraudes)
        
        # Criar dicionário de features
        features_dict = {
            'perda_peso_pct': perda_peso_pct,
            'excesso_combustivel_pct': excesso_combustivel_pct,
            'paradas_nao_previstas': paradas_nao_previstas,
            'rota_alterada': rota_alterada,
            'historico_fraudes': historico_fraudes,
            'avaliacao_media': avaliacao_media,
            'tempo_empresa_anos': tempo_empresa_anos,
            'diferenca_tempo_pct': diferenca_tempo_pct,
            'velocidade_media_kmh': velocidade_media_kmh,
            'consumo_por_km': consumo_por_km,
            'paradas_alta': paradas_alta,
            'avaliacao_baixa': avaliacao_baixa,
            'historico_fraude_positivo': historico_fraude_positivo,
            'risco_combinado': risco_combinado,
            'capacidade_kg': capacidade_kg,
            'idade': idade
        }
        
        st.markdown("---")
        
        if st.button("🔮 Fazer Previsão", type="primary", use_container_width=True):
            with st.spinner("Analisando..."):
                prediction, probability = predict_fraud(model, scaler, features_dict)
            
            st.markdown("### 📊 Resultado da Previsão")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if prediction == 1:
                    st.error("### ⚠️ FRAUDE DETECTADA")
                else:
                    st.success("### ✅ OPERAÇÃO NORMAL")
            
            with col2:
                st.metric("Probabilidade de Fraude", f"{probability * 100:.2f}%")
            
            with col3:
                if probability < 0.3:
                    risk_level = "🟢 BAIXO"
                    risk_color = "green"
                elif probability < 0.6:
                    risk_level = "🟡 MÉDIO"
                    risk_color = "orange"
                else:
                    risk_level = "🔴 ALTO"
                    risk_color = "red"
                
                st.metric("Nível de Risco", risk_level)
            
            # Gauge da probabilidade
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                title={'text': "Probabilidade de Fraude (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkred"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 60], 'color': "lightyellow"},
                        {'range': [60, 100], 'color': "lightcoral"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Recomendações
            st.markdown("### 💡 Recomendações")
            
            if prediction == 1:
                st.error("""
                **AÇÃO NECESSÁRIA:**
                
                1. 🚨 Alertar equipe de segurança imediatamente
                2. 🔍 Investigar o motorista e a viagem
                3. 📞 Entrar em contato com o motorista
                4. 🛑 Considerar suspensão temporária
                5. 📋 Documentar todos os detalhes da ocorrência
                """)
            else:
                if probability > 0.3:
                    st.warning("""
                    **MONITORAMENTO RECOMENDADO:**
                    
                    1. 👀 Acompanhar a viagem de perto
                    2. 📞 Manter contato regular com o motorista
                    3. 📊 Verificar relatórios ao final da viagem
                    """)
                else:
                    st.success("""
                    **OPERAÇÃO APROVADA:**
                    
                    1. ✅ Viagem autorizada para prosseguir
                    2. 📊 Monitoramento padrão recomendado
                    3. 📝 Registrar conclusão da viagem normalmente
                    """)

# Footer
st.markdown("---")
st.caption("Sistema de Previsão desenvolvido com Streamlit e Scikit-learn • Versão Corrigida")