"""Entrena y evalúa el clasificador de la guía sobre datos históricos."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
NUMERIC = ['edad', 'visitas_ultimos_90_dias', 'gasto_promedio', 'dias_desde_ultima_visita', 'usa_programa_fidelidad', 'descuentos_utilizados', 'calificacion_promedio', 'frecuencia_compras']
CATEGORICAL = ['canal_compra', 'producto_favorito']
FEATURES = NUMERIC + CATEGORICAL

def train():
    df = pd.read_csv(ROOT / 'clientes_historicos.csv')
    required = FEATURES + ['regresa_30_dias']
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f'Faltan columnas: {missing}')
    if df['regresa_30_dias'].isna().any() or set(df['regresa_30_dias'].unique()) != {0, 1}:
        raise ValueError('El target debe contener ambas clases 0 y 1, sin nulos.')
    if 'cliente_id' in df and df['cliente_id'].duplicated().any():
        raise ValueError('Hay clientes duplicados; revisar antes de dividir el dataset.')
    for name in NUMERIC:
        df[name] = pd.to_numeric(df[name], errors='raise')
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df['regresa_30_dias'], test_size=.2, random_state=42, stratify=df['regresa_30_dias'])
    preprocess = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median'), NUMERIC),
        ('categorical', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), CATEGORICAL),
    ])
    model = Pipeline([('preprocess', preprocess), ('classifier', RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight='balanced', random_state=42, n_jobs=-1))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    pos = list(model.classes_).index(1)
    prob = model.predict_proba(X_test)[:, pos]
    metrics = {
        'train_rows': len(X_train), 'test_rows': len(X_test), 'random_state': 42,
        'accuracy': accuracy_score(y_test, pred), 'precision': precision_score(y_test, pred, zero_division=0),
        'recall': recall_score(y_test, pred, zero_division=0), 'f1': f1_score(y_test, pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, prob), 'confusion_matrix': confusion_matrix(y_test, pred, labels=[0,1]).tolist(),
        'majority_baseline_accuracy': float((y_test == y_train.mode()[0]).mean()),
        'scope': 'Holdout estratificado 80/20; no demuestra desempeño futuro en producción.',
    }
    metadata = {'categories': {c: sorted(str(x) for x in X_train[c].dropna().unique()) for c in CATEGORICAL}, 'defaults': {c: float(X_train[c].median()) for c in NUMERIC}}
    joblib.dump(model, ROOT / 'model.joblib', compress=3)
    (ROOT / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    (ROOT / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    train()
