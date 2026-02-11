import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    roc_curve,
    precision_recall_curve
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import joblib
from pathlib import Path

def train_random_forest(X_train, y_train, balanced=True):
    """
    Treina modelo Random Forest
    
    Args:
        X_train: Features de treino
        y_train: Target de treino
        balanced: Se True, usa class_weight='balanced'
        
    Returns:
        Modelo treinado
    """
    params = {
        'n_estimators': 200,
        'max_depth': 10,
        'min_samples_split': 10,
        'min_samples_leaf': 4,
        'random_state': 42,
        'n_jobs': -1
    }
    
    if balanced:
        params['class_weight'] = 'balanced'
    
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    
    return model

def train_xgboost(X_train, y_train):
    """
    Treina modelo XGBoost
    
    Args:
        X_train: Features de treino
        y_train: Target de treino
        
    Returns:
        Modelo treinado
    """
    # Calcular scale_pos_weight para desbalanceamento
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    params = {
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 200,
        'objective': 'binary:logistic',
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    return model

def train_lightgbm(X_train, y_train):
    """
    Treina modelo LightGBM
    
    Args:
        X_train: Features de treino
        y_train: Target de treino
        
    Returns:
        Modelo treinado
    """
    # Calcular scale_pos_weight
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    params = {
        'num_leaves': 31,
        'max_depth': 10,
        'learning_rate': 0.1,
        'n_estimators': 200,
        'objective': 'binary',
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }
    
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    
    return model


def apply_smote(X_train, y_train):
    """
    Aplica SMOTE para balancear classes
    
    Args:
        X_train: Features de treino
        y_train: Target de treino
        
    Returns:
        tuple: (X_resampled, y_resampled)
    """
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    return X_resampled, y_resampled

def evaluate_model(model, X_test, y_test):
    """
    Avalia performance do modelo
    
    Args:
        model: Modelo treinado
        X_test: Features de teste
        y_test: Target de teste
        
    Returns:
        Dict com métricas de avaliação
    """
    # Predições
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    # Métricas
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    # ROC-AUC
    try:
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    except:
        roc_auc = None
        fpr, tpr, thresholds = None, None, None
    
    # Precision-Recall curve
    precision, recall, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
    
    results = {
        'classification_report': report,
        'confusion_matrix': cm,
        'roc_auc': roc_auc,
        'roc_curve': (fpr, tpr, thresholds),
        'pr_curve': (precision, recall, pr_thresholds),
        'accuracy': report['accuracy'],
        'precision': report['1']['precision'],
        'recall': report['1']['recall'],
        'f1_score': report['1']['f1-score']
    }
    
    return results

def cross_validate_model(model, X, y, cv=5):
    """
    Realiza validação cruzada
    
    Args:
        model: Modelo a ser validado
        X: Features
        y: Target
        cv: Número de folds
        
    Returns:
        Dict com scores de validação cruzada
    """
    scoring = ['accuracy', 'precision', 'recall', 'f1']
    
    scores = {}
    for metric in scoring:
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=metric)
        scores[metric] = {
            'mean': cv_scores.mean(),
            'std': cv_scores.std(),
            'scores': cv_scores
        }
    
    return scores

def train_and_evaluate_all_models(X, y, test_size=0.2, use_smote=False):
    """
    Treina e avalia todos os modelos - CORRIGIDO PARA EVITAR DATA LEAKAGE
    
    Args:
        X: Features (DataFrame sem normalização)
        y: Target
        test_size: Proporção de teste
        use_smote: Se True, aplica SMOTE no treino
        
    Returns:
        tuple: (results, X_test, y_test, scaler)
    """
    # PASSO 1: Split dos dados ANTES de qualquer processamento
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"📊 Dados divididos: {len(X_train)} treino, {len(X_test)} teste")
    print(f"   Distribuição treino - Normal: {(y_train == 0).sum()}, Fraude: {(y_train == 1).sum()}")
    print(f"   Distribuição teste - Normal: {(y_test == 0).sum()}, Fraude: {(y_test == 1).sum()}")
    
    # PASSO 2: Aplicar SMOTE APENAS no conjunto de treino (se solicitado)
    if use_smote:
        print("🔄 Aplicando SMOTE...")
        X_train, y_train = apply_smote(X_train, y_train)
        print(f"   Após SMOTE - Normal: {(y_train == 0).sum()}, Fraude: {(y_train == 1).sum()}")
    
    # PASSO 3: Normalizar - FIT apenas no treino, TRANSFORM em ambos
    print("📏 Normalizando features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # FIT + TRANSFORM no treino
    X_test_scaled = scaler.transform(X_test)  # Apenas TRANSFORM no teste
    
    # PASSO 4: Treinar modelos
    print("🤖 Treinando modelos...")
    models = {
        'Random Forest': train_random_forest(X_train_scaled, y_train),
        'XGBoost': train_xgboost(X_train_scaled, y_train),
        'LightGBM': train_lightgbm(X_train_scaled, y_train)
    }
    
    # PASSO 5: Avaliar modelos
    print("📈 Avaliando modelos...")
    results = {}
    for name, model in models.items():
        results[name] = {
            'model': model,
            'evaluation': evaluate_model(model, X_test_scaled, y_test)
        }
        print(f"   {name}: F1-Score = {results[name]['evaluation']['f1_score']:.4f}")
    
    return results, X_test_scaled, y_test, scaler


def save_model(model, scaler, base_dir=None):
    """
    Salva modelo e scaler - CORRIGIDO
    
    Args:
        model: Modelo treinado
        scaler: Scaler usado
        base_dir: Diretório base (opcional, usa Path atual se None)
    
    Returns:
        tuple: (model_path, scaler_path, success)
    """
    try:
        # Definir diretório base
        if base_dir is None:
            base_dir = Path.cwd()
        else:
            base_dir = Path(base_dir)
        
        # Criar diretório models
        models_dir = base_dir / 'models'
        models_dir.mkdir(parents=True, exist_ok=True)
        
        # Caminhos completos
        model_path = models_dir / 'fraud_detector.pkl'
        scaler_path = models_dir / 'scaler.pkl'
        
        # Salvar
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        
        return str(model_path), str(scaler_path), True
        
    except Exception as e:
        print(f"Erro ao salvar modelo: {e}")
        return None, None, False


def load_model(base_dir=None):
    """
    Carrega modelo e scaler salvos - CORRIGIDO
    
    Args:
        base_dir: Diretório base (opcional, usa Path atual se None)
        
    Returns:
        tuple: (model, scaler)
    """
    try:
        # Definir diretório base
        if base_dir is None:
            base_dir = Path.cwd()
        else:
            base_dir = Path(base_dir)
        
        model_path = base_dir / 'models' / 'fraud_detector.pkl'
        scaler_path = base_dir / 'models' / 'scaler.pkl'
        
        if model_path.exists() and scaler_path.exists():
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            return model, scaler
        else:
            return None, None
            
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
        return None, None


def predict_fraud(model, scaler, features_dict):
    """
    Realiza predição para novas entradas
    
    Args:
        model: Modelo treinado
        scaler: Scaler usado no treino
        features_dict: Dicionário com features
        
    Returns:
        tuple: (prediction, probability)
    """
    # Criar DataFrame com features
    df_features = pd.DataFrame([features_dict])
    
    # Normalizar
    X_scaled = scaler.transform(df_features)
    
    # Predição
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0, 1] if hasattr(model, 'predict_proba') else prediction
    
    return int(prediction), float(probability)