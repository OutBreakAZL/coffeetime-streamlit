# CoffeeTime Café

Predicción de retorno de clientes durante los próximos 30 días con Random Forest Classifier y Streamlit. Target: `regresa_30_dias` (1 = regresa; 0 = no regresa). Se excluye `cliente_id` de las entradas.

## Aplicación publicada

https://coffeetime-retorno-azl.streamlit.app/

Repositorio: https://github.com/OutBreakAZL/coffeetime-streamlit

## Ejecución local

Requiere Python 3.12 y las versiones de requirements.txt.

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS o Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
python -m unittest discover -s . -v
streamlit run app.py
```

El modelo entrenado, sus metadatos y métricas ya están en el repositorio. Para reproducir el entrenamiento se utiliza clientes_historicos.csv. Publicar únicamente datos educativos sintéticos o anonimizados. La aplicación no almacena las entradas del formulario.

## Entrenamiento y evaluación

1,500 clientes; separación estratificada 80/20 con semilla 42: 1,200 para entrenamiento y 300 para evaluación. El pipeline agrupa imputación, codificación de categorías y Random Forest de 300 árboles. El preprocesamiento se ajusta únicamente con entrenamiento. Las categorías del formulario provienen de ese conjunto.

| Métrica | Resultado |
|---|---:|
| Accuracy | 66.00 % |
| Precision de retorno | 71.36 % |
| Recall de retorno | 78.76 % |
| F1 de retorno | 74.88 % |
| ROC AUC | 0.6465 |
| Accuracy de clase mayoritaria | 64.33 % |

Matriz de confusión: TN=46, FP=61, FN=41, TP=152. La mejora de accuracy frente a la clase mayoritaria es de 1.67 puntos porcentuales. Su uso es educativo; no se ha demostrado utilidad comercial ni validado temporalmente. La probabilidad no tiene calibración independiente.

## Entrenamiento reproducible en GitHub

Ejecutar manualmente Entrenar y evaluar CoffeeTime en Actions. El flujo entrena, ejecuta tres pruebas y, solo si pasan, guarda model.joblib, metadata.json y metrics.json en el repositorio. También conserva un artefacto descargable durante siete días.

Ejecución verificada: https://github.com/OutBreakAZL/coffeetime-streamlit/actions/runs/46223354630

## Despliegue

Streamlit Community Cloud: repositorio OutBreakAZL/coffeetime-streamlit, rama main, archivo app.py y Python 3.12. Mantener las versiones de requirements.txt. Utilizar únicamente archivos joblib exportados por el equipo.

## Evidencias

- Código fuente y modelo entrenado en este repositorio.
- URL pública indicada arriba.
- Tres pruebas aprobadas en GitHub Actions: inferencia del pipeline guardado, consistencia del holdout y predicción desde el formulario.
- Dos perfiles verificados en la aplicación: 65.5 % (regresará) y 29.4 % (no regresará).

El segundo perfil utilizó edad 35, una visita, gasto S/ 21.90, 60 días desde la última visita, un descuento, calificación 4.10, frecuencia 0.33, canal Aplicación, producto Bebidas frías y fidelidad Sí.
