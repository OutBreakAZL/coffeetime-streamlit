"""Interfaz educativa de inferencia; no almacena los datos del formulario."""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='CoffeeTime Café', page_icon='☕')
st.title('☕ CoffeeTime Café')
st.subheader('Predicción de retorno de clientes')
st.write('Estima si un cliente regresará durante los próximos 30 días.')
st.caption('Demostración educativa. Utiliza perfiles ficticios, sin nombres ni datos de contacto.')

@st.cache_resource
def load_resources():
    model = joblib.load(ROOT / 'model.joblib')
    metadata = json.loads((ROOT / 'metadata.json').read_text(encoding='utf-8'))
    if set(model.classes_) != {0, 1}:
        raise ValueError('Modelo incompatible con las clases de retorno.')
    return model, metadata

try:
    model, metadata = load_resources()
except FileNotFoundError:
    st.error('Falta publicar el modelo entrenado y sus metadatos. Ejecuta train_model.py y añade model.joblib y metadata.json al proyecto.')
    st.stop()
except Exception:
    st.error('No se pudo cargar el modelo. Revisa los archivos y las versiones de las dependencias.')
    st.stop()

defaults = metadata['defaults']
with st.form('customer_form'):
    left, right = st.columns(2)
    with left:
        edad = st.number_input('Edad', min_value=0, max_value=120, value=int(defaults['edad']))
        visitas = st.number_input('Visitas últimos 90 días', min_value=0, value=int(defaults['visitas_ultimos_90_dias']))
        gasto = st.number_input('Gasto promedio en soles', min_value=0., value=defaults['gasto_promedio'])
        dias = st.number_input('Días desde última visita', min_value=0, value=int(defaults['dias_desde_ultima_visita']))
        descuentos = st.number_input('Descuentos utilizados', min_value=0, value=int(defaults['descuentos_utilizados']))
    with right:
        calificacion = st.number_input('Calificación promedio', min_value=1., max_value=5., value=defaults['calificacion_promedio'])
        frecuencia = st.number_input('Frecuencia de compras', min_value=0., value=defaults['frecuencia_compras'])
        canal = st.selectbox('Canal de compra', metadata['categories']['canal_compra'])
        producto = st.selectbox('Producto favorito', metadata['categories']['producto_favorito'])
        fidelidad = st.selectbox('¿Usa programa de fidelidad?', ['Sí', 'No'])
    submitted = st.form_submit_button('Predecir retorno')

if submitted:
    customer = pd.DataFrame([{'edad': edad, 'visitas_ultimos_90_dias': visitas, 'gasto_promedio': gasto, 'dias_desde_ultima_visita': dias, 'usa_programa_fidelidad': int(fidelidad == 'Sí'), 'descuentos_utilizados': descuentos, 'calificacion_promedio': calificacion, 'frecuencia_compras': frecuencia, 'canal_compra': canal, 'producto_favorito': producto}])
    try:
        prediction = int(model.predict(customer)[0])
        probability = float(model.predict_proba(customer)[0, list(model.classes_).index(1)])
    except Exception:
        st.error('No se pudo calcular la predicción. Revisa el formato de los datos y el modelo publicado.')
    else:
        st.divider()
        st.metric('Probabilidad estimada de retorno', f'{probability:.1%}')
        if prediction == 1:
            st.success('El modelo estima que el cliente REGRESARÁ.')
        else:
            st.warning('El modelo estima que el cliente NO REGRESARÁ.')
        st.caption('Umbral de decisión del clasificador: 50 %. Es una estimación, no una garantía. La probabilidad no ha sido calibrada por separado.')

if (ROOT / 'metrics.json').exists():
    with st.expander('Evaluación del modelo'):
        metrics = json.loads((ROOT / 'metrics.json').read_text(encoding='utf-8'))
        st.write({name: round(metrics[name], 4) for name in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']})
        st.caption(f"Evaluación sobre {metrics['test_rows']} clientes separados del entrenamiento. Estas métricas no son garantías de producción.")
