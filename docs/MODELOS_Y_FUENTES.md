# Modelos, algoritmos y fuentes

## Perfil ejecutado para el jurado

| Componente | Identidad | Función |
| --- | --- | --- |
| Clasificador de oraciones | `l2_multinomial_lbfgs_pubmed20k_csabstruct_v2` | Regresión logística multinomial L2; 45.000 n-gramas TF-IDF y 22 rasgos; inferencia NumPy |
| Recuperación local predeterminada | BM25 top-30 + `cross-encoder/ms-marco-MiniLM-L6-v2` ONNX | Ordenar pistas del expediente; no decide veredictos |
| Recuperación local opcional | `sentence-transformers/all-MiniLM-L6-v2` ONNX | Embeddings con `--pistas minilm`; no decide veredictos |
| Verificación | Módulos Python incluidos, NumPy y SciPy | Recalcular operaciones implementadas y comprobar condiciones |
| Proveedor API opcional | Google Gemini API, `gemini-3-flash-preview` | Agente acotado; solo se activa con `GEMINI_API_KEY`. Modelo y versión devuelta se registran por corrida |

Los pesos del clasificador ocupan 857.359 bytes. `modelos/clasificador/modelo_jurado.sha256.json` fija sus hashes junto con los metadatos. `telemetria.json` registra las versiones exactas de Python y librerías usadas en la corrida. El comando del jurado verifica los hashes antes de ejecutar.

## Entrenamiento del clasificador

PubMed 20k RCT aportó 179.790 oraciones de entrenamiento y CSAbstruct 7.860: 187.650 en total, más 144 anclas sintéticas de texto editorial. La implementación comparó regresión logística y MLP; los pesos distribuidos pertenecen a la regresión logística. Los metadatos de búsqueda, particiones y resultados están en `modelos/clasificador/modelo_oraciones.json`; el código está en `motor/ia/entrenar_clasificador.py`.

Los resultados del test oficial influyeron en iteraciones posteriores. Por eso las métricas de clasificación allí guardadas son exploratorias. F1 de identificación de hallazgos no mide precisión de verificación científica. El cribado léxico de contaminación no detecta toda paráfrasis ni contaminación de modelos preentrenados.

| Fuente | Crédito y acceso | Derechos documentados |
| --- | --- | --- |
| PubMed 20k RCT | Dernoncourt y Lee, IJCNLP 2017; https://github.com/Franck-Dernoncourt/pubmed-rct | Los autores no identifican una licencia clara del dataset; algunos abstracts pueden tener copyright. No se redistribuye el corpus en este paquete. |
| CSAbstruct | Cohan et al., EMNLP 2019; https://huggingface.co/datasets/allenai/csabstruct | La ficha declara Apache-2.0; no establece por sí sola todos los derechos sobre cada abstract de origen. No se redistribuye el corpus. |

La disponibilidad pública de un corpus no equivale automáticamente a una licencia de cualquier uso. Esta entrega documenta esas incertidumbres; la licencia MIT del código no las elimina.

## Modelos y corpus evaluados durante el desarrollo

La entrega ZIP anterior no requiere Qwen. En la carpeta activa, el modo `qwen` ahora usa el modelo 8B instalado como agente de herramientas acotadas sobre texto. Los demás experimentos de esta tabla conservan su estado; no se afirma una mejora de precisión por activar el agente.

| Modelo | Versión o revisión registrada | Uso y resultado |
| --- | --- | --- |
| Qwen2.5 | `qwen2.5:1.5b`, Ollama local | Baseline de selección y lectura; la etiqueta histórica no proporciona aquí un digest exacto reproducible. No se utiliza en el comando del jurado. |
| Qwen3-VL-4B-Instruct | revisión `1cd86afb9a95c410a6038ab3b40d8b578c892266`, Q4_K_M, proyector F16 | Piloto de lectura y propuestas estadísticas; detectados errores de conteos e hipótesis |
| Qwen3-VL-8B-Instruct | revisión `f982a07559d4a2f6c8744d840bf6fccab30eea96`, Q4_K_M, proyector F16 | Pilotos históricos de lectura/transcripción; ahora también agente local por defecto del lanzador de esta PC. Solo propone acciones; el contrato determinista decide cambios de veredicto |
| llama.cpp | `b12977`, Vulkan local | Runtime de los lectores VL opcionales |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a`, ONNX cuantizado | Ranking de pistas locales; sustituido por BM25 en el paquete ligero, sin cambiar veredictos |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, ONNX cuantizado | Recuperación experimental |
| Reranker QASPER local | esquema `qasper_reading_v1`; hash de pesos `7a535c5b5dd09626de741e01ac577e09309876201fce9384fbf870a8bdf85d0b` | No aprobado como predeterminado: mejora no demostrada frente al recuperador existente |

Las fuentes de los modelos opcionales son los repositorios Qwen, sentence-transformers y cross-encoder en Hugging Face y https://github.com/ggml-org/llama.cpp. Los instaladores utilizados durante el desarrollo registran las revisiones y SHA-256 de los archivos. Los pesos grandes no se redistribuyen en el ZIP.

SciFact (https://github.com/allenai/scifact, licencia declarada CC-BY-NC-2.0) se usó en un benchmark de recuperación de desarrollo; no alimenta los veredictos ni los pesos del clasificador distribuido. QASPER (https://github.com/allenai/qasper-dataset) se usó para un reranker experimental. SEM-TAB-FACTS manual se preparó como tarea de lectura; SciTab se reservó para evaluación separada y Evidence Inference se catalogó. Preparar o descargar un corpus no demuestra mejora del sistema. Ninguno de estos corpus se considera evidencia sobre los cinco papers del concurso ni se incluye en el ZIP.

La asistencia de desarrollo incluyó herramientas de programación con IA (Codex/OpenAI y material aportado por el participante). Este registro no acredita versiones de otras herramientas históricas que no quedaron registradas. La inferencia base es local y está identificada por hashes; la API opcional registra proveedor y versión devuelta.

## API añadida el 8 de diciembre de 2026

Google `gemini-3-flash-preview` funcionó en el piloto sobre tres pendientes; no añadió verificaciones completas. Se intentó `gemini-3.1-pro-preview`, pero respondió HTTP 429 con cuota cero y no produjo una revisión científica. No se entrenaron nuevos pesos. Los modelos configurables adicionales en `motor/ia/gemini_cliente.py` no se consideran evaluados por estar enumerados.

Las versiones de herramientas históricas de desarrollo no registradas permanecen desconocidas; no se inventan identificadores. Las fuentes y los algoritmos reutilizados se declaran aquí y en los manifiestos locales.

## Activación en el comando local

`./ejecutar_deslinde.sh` ejecuta clasificador y Cross-Encoder en CPU más el agente Qwen3-VL-8B local, con hasta 5 pendientes y 12 llamadas. `--modo local` omite Qwen. `--modo ligero` conserva la entrega anterior con BM25; `--modo gemini` solicita el agente de Google con clave de entorno. El lector visual experimental continúa separado del agente, que trabaja con texto extraído. El visor y el recibo registran inferencias y tokens locales por separado de los tokens de API.

## OCR de páginas escaneadas

El lector usa Poppler y Tesseract. Cuando falta el idioma inglés del sistema, las páginas con poco texto disponen de una copia de `eng.traineddata` de tessdata_fast bajo Apache-2.0. La revisión es `87416418657359cb625c412a48b6e1d6d41c29bd`. El peso, la licencia y el hash están en `modelos/ocr/`. La extracción de texto funciona en CPU. [Fuente del modelo](https://github.com/tesseract-ocr/tessdata_fast/tree/87416418657359cb625c412a48b6e1d6d41c29bd).
