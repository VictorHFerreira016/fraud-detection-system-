"""
Script para treinar modelos inicialmente
Execute este script para treinar e salvar os modelos antes de usar a aplicação
"""
import sys
from pathlib import Path

# Adicionar diretório raiz ao path
sys.path.append(str(Path(__file__).parent))

from utils.data_loader import load_all_data
from utils.feature_engineering import prepare_data_for_training, analyze_feature_importance
from utils.ml_models import train_and_evaluate_all_models, save_model

def main():
    print("="*60)
    print("SISTEMA DE DETECÇÃO DE FRAUDE - TREINO DE MODELOS")
    print("="*60)
    
    # Carregar dados
    print("\n[1/5] Carregando dados...")
    df = load_all_data()
    print(f"✓ Dados carregados: {len(df)} amostras")
    
    # Preparar features
    print("\n[2/5] Preparando features...")
    X, y, feature_names, scaler = prepare_data_for_training(df)
    print(f"✓ Features preparadas: {len(feature_names)} features")
    print(f"  - Fraudes: {y.sum()} ({y.sum()/len(y)*100:.2f}%)")
    print(f"  - Normais: {len(y) - y.sum()} ({(len(y) - y.sum())/len(y)*100:.2f}%)")
    
    # Treinar modelos
    print("\n[3/5] Treinando modelos...")
    print("  Isso pode levar alguns minutos...")
    
    results, X_test, y_test = train_and_evaluate_all_models(
        X, y,
        test_size=0.4,
        use_smote=False
    )
    
    print("\n✓ Modelos treinados!")
    
    # Avaliar modelos
    print("\n[4/5] Avaliando performance...")
    print("\n" + "-"*60)
    print(f"{'Modelo':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-"*60)
    
    best_f1 = 0
    best_model_name = None
    best_model = None
    
    for name, result in results.items():
        eval_metrics = result['evaluation']
        
        print(f"{name:<20} {eval_metrics['accuracy']:<12.4f} {eval_metrics['precision']:<12.4f} "
              f"{eval_metrics['recall']:<12.4f} {eval_metrics['f1_score']:<12.4f}")
        
        if eval_metrics['f1_score'] > best_f1:
            best_f1 = eval_metrics['f1_score']
            best_model_name = name
            best_model = result['model']
    
    print("-"*60)
    print(f"\n🏆 Melhor modelo: {best_model_name} (F1-Score: {best_f1:.4f})")
    
    # Importância das features
    print("\n[5/5] Analisando importância das features...")
    feature_importance = analyze_feature_importance(best_model, feature_names)
    
    if feature_importance is not None:
        print("\nTop 10 Features Mais Importantes:")
        print("-"*60)
        for idx, row in feature_importance.head(10).iterrows():
            print(f"  {row['feature']:<30} {row['importance']:.4f}")
    
    # Salvar modelo
    print("\n" + "="*60)
    save_choice = input("\nDeseja salvar o melhor modelo? (s/n): ").lower()
    
    if save_choice == 's':
        save_model(best_model, scaler)
        print("\n✅ Modelo salvo com sucesso!")
        print("\nVocê já pode usar a aplicação Streamlit!")
    else:
        print("\n⚠️  Modelo não foi salvo. Você precisará treinar novamente na aplicação.")
    
    print("\n" + "="*60)
    print("TREINO CONCLUÍDO!")
    print("="*60)
    print("\nPara iniciar a aplicação, execute:")
    print("  streamlit run Home.py")
    print("="*60)

if __name__ == "__main__":
    main()
