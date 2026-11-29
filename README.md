# CoffeeTime Café

Laboratorio de Metodologías de Data Science. Predicción de retorno de clientes durante los próximos 30 días con Random Forest Classifier y Streamlit.

El objetivo es `regresa_30_dias`: 1 significa retorno y 0 significa que no regresa. `cliente_id` se excluye de las entradas del modelo. La aplicación muestra una clase y una probabilidad estimada; no predice el ticket de compra ni almacena los datos del formulario.

## Preparación

Python 3.12. Colocar el CSV educativo `clientes_historicos.csv` junto a `train_model.py`. Publicar únicamente datos sintéticos o anonimizados; nunca credenciales ni información que identifique personas reales.

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS o Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
python -m unittest discover -s . -v
streamlit run app.py
```

También puede ejecutarse el workflow manual **Entrenar y evaluar CoffeeTime** en GitHub Actions. Genera un artefacto con `model.joblib`, `metadata.json` y `metrics.json`. Tras comprobar las pruebas y las métricas, incorporar esos tres archivos a la raíz del repositorio antes de desplegar.

## Evaluación

Separación estratificada 80/20 con semilla 42. El preprocesamiento se ajusta exclusivamente en entrenamiento y se guarda con el clasificador en un pipeline. Las categorías del formulario se obtienen del entrenamiento. Las métricas reales se guardan en `metrics.json`: accuracy, precision, recall, F1, ROC AUC, matriz de confusión y comparación con la clase mayoritaria. Una evaluación aleatoria educativa no sustituye una validación temporal ni prueba desempeño real futuro.

## Despliegue

En Streamlit Community Cloud elegir este repositorio, rama `main`, archivo `app.py` y Python 3.12. Mantener las versiones de `requirements.txt`. No cargar archivos joblib de fuentes desconocidas. El servicio educativo y las probabilidades sin calibración independiente no son una garantía de disponibilidad ni de comportamiento individual.

## Evidencias de entrega

- Enlace al repositorio de GitHub.
- Modelo entrenado `model.joblib` en el repositorio.
- URL real de la aplicación de Streamlit.
- Captura de una predicción con un perfil ficticio.

La URL pública y las métricas solo se incorporarán a la entrega después de verificarlas.

