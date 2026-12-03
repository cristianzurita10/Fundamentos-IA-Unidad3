# Fundamentos de IA · Unidad 3

Metaheurísticas aplicadas y aprendizaje automático supervisado. El repositorio reúne una práctica de búsqueda de ciclos hamiltonianos, un crawler de anime y cuatro experimentos de clasificación. Los experimentos usan semillas fijas y guardan sus resultados sin abrir ventanas.

## Instalación

Usa Python 3.11 o posterior. Desde la raíz del repositorio, crea un entorno virtual e instala las dependencias.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS, usa `./.venv/bin/python -m pip install -r requirements.txt` y `source .venv/bin/activate`. Los comandos siguientes usan `python` del entorno activado.

## 01 · FHCP Challenge

`demostracion_fhcp.py` aplica recocido simulado a una instancia didáctica de 12 vértices. Comienza con una permutación aleatoria, propone vecinos invirtiendo segmentos y minimiza el número de aristas ausentes en el recorrido cerrado. Una penalización de cero certifica un ciclo hamiltoniano para la ruta encontrada. Una penalización positiva al agotar el presupuesto deja la búsqueda inconclusa.

```text
python 01-fhcp-challenge/demostracion_fhcp.py
python 01-fhcp-challenge/demostracion_fhcp.py 01-fhcp-challenge/instancias_demo/ciclo12.hcp --semilla 42 --iteraciones 12000
```

El lector acepta instancias `.hcp` con `DIMENSION`, `EDGE_DATA_FORMAT: EDGE_LIST`, `EDGE_DATA_SECTION` y vértices numerados desde 1. En `01-fhcp-challenge/resultados_demo/` quedan `recocido_fhcp.png`, con el recorrido y su evolución, y `resumen_fhcp.txt`, con los parámetros y el resultado. En el gráfico, una arista ausente del recorrido se dibuja discontinua.

## 02 · Crawler de anime

`crawler.py` descubre fichas en JKAnime y escribe URL, título, géneros y reseña en un CSV. La captura incluida, `animes_jkanime.csv`, se puede consultar directamente. Para generar otra captura, ejecuta el crawler desde un subdirectorio, porque escribe `animes_jkanime.csv` en el directorio actual.

```powershell
New-Item -ItemType Directory -Force 02-crawler-anime/capturas | Out-Null
Push-Location 02-crawler-anime/capturas
python ../crawler.py
Pop-Location
```

La captura en vivo necesita acceso al sitio. Las pruebas usan HTML de ejemplo y una captura simulada para verificar la extracción, el descubrimiento y la escritura del CSV.

## 03 · Aprendizaje supervisado

```text
python 03-aprendizaje-supervisado/knn_manual.py
python 03-aprendizaje-supervisado/tree_clasificator.py
python 03-aprendizaje-supervisado/perceptron_desde_cero.py
python 03-aprendizaje-supervisado/knn_colab.py
```

Los cuatro scripts aceptan `--salida RUTA`. Sus rutas por defecto se encuentran debajo de `03-aprendizaje-supervisado/resultados/`.

| Experimento | Diseño | Archivos de salida |
| --- | --- | --- |
| K-NN manual | Clasificador NumPy con distancias euclidiana, Manhattan y Minkowski con `p=3`. Usa `k=7` y una partición estratificada del mismo conjunto de dos lunas solapadas para las tres distancias. Ante un empate de votos gana la clase del vecino más cercano entre las clases empatadas. | `knn_manual/metricas_knn_manual.csv` contiene exactitud, F1 macro y las cuatro celdas de la matriz de confusión. `knn_manual/regiones_knn_manual.png` usa los mismos ejes y puntos de prueba para las tres regiones. |
| Árbol y bosque | Dataset Wine. Compara seis profundidades con validación cruzada estratificada de cinco particiones sobre entrenamiento. Selecciona por F1 macro medio, con preferencia por la menor profundidad en empates, y mide el resultado en el 25 % reservado. | `arboles/validacion_profundidades.csv`, `arboles/metricas_prueba.csv` y tres gráficas de validación, importancia por reducción de impureza y estructura completa del árbol elegido. |
| Perceptrón | Aprende un separador lineal para datos sintéticos con margen y aplica el mismo algoritmo a XOR. El historial distingue las actualizaciones durante la época de los errores medidos al terminarla. | `perceptron/historial_perceptron.csv` registra pesos, sesgo y errores. `perceptron/frontera_y_errores_perceptron.png` muestra las fronteras finales y la evolución. |
| K-NN del cuaderno | `Proyecto_KNN_Colab.ipynb` compara niveles de ruido, selecciona `k` por validación cruzada e ilustra la votación. `knn_colab.py` ejecuta ese experimento y añade la exportación de resultados. | `colab_recuperado/resultados_knn.csv`, `colab_recuperado/experimentos_knn.png` y `colab_recuperado/matriz_confusion_knn.png`. |

En las matrices de confusión, las filas representan las clases reales y las columnas las predichas. El F1 macro promedia el F1 de cada clase con el mismo peso.

## Resultados de referencia

- FHCP pasó de nueve aristas ausentes a cero en la instancia didáctica. El recorrido obtenido visita los 12 vértices y vuelve al inicial.
- K-NN manual obtuvo 90,56 % de exactitud con distancia euclidiana y 90,00 % con Manhattan y Minkowski en la misma muestra de prueba.
- En Wine, la validación seleccionó profundidad 3 para el árbol y 2 para el bosque. Ambos acertaron 43 de las 45 muestras reservadas.
- El perceptrón clasificó las 80 muestras separables en dos épocas. Conservó errores a lo largo de las 30 épocas de XOR.

## Pruebas

Desde la raíz, ejecuta la suite completa o limita la ejecución a una práctica.

```text
python -m pytest -q
python -m pytest 01-fhcp-challenge -q
python -m pytest 02-crawler-anime -q
python -m pytest 03-aprendizaje-supervisado -q
```

## Procedencia del material

| Material solicitado | Material disponible en esta copia |
| --- | --- |
| `Entrega_FHCP/` | Por localizar. `01-fhcp-challenge/` contiene una demostración nueva, con su propia instancia, análisis y gráfica. |
| `web-crawler-jkanime/` | Se integraron `crawler.py` y `animes_jkanime.csv` de la carpeta local `crawler_anime`. La carpeta solicitada sigue por localizar. |
| `knn_colab.py`, `knn_colab.ipynb`, `resultados_knn.csv`, `experimentos_knn.png`, `matriz_confusion_knn.png` | Se conservó el cuaderno local `Proyecto_KNN_Colab.ipynb`. El script y los tres resultados proceden de su código. Los archivos con los nombres originales solicitados siguen por localizar. |
| `simple-eda-decision-tree-classification.ipynb` y `hyperparameter.py` | Archivos por localizar. La práctica nueva de árboles permite comparar profundidades. |
# Fundamentos-IA-Unidad3
