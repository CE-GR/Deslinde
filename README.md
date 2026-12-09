# Deslinde

Deslinde revisa afirmaciones científicas a partir del artículo, sus datos y sus suplementos. Para cada afirmación registra el cálculo, la evidencia y un veredicto.

## Ejecutar un artículo o una colección

El entorno probado usa Linux, Python 3.14, Poppler (`pdftotext` y `pdftoppm`) y Tesseract. El paquete incluye los datos de OCR en inglés para documentos escaneados.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-recuperador.txt
.venv/bin/python ejecutar_jurado.py --entrada "/ruta/al/articulo_o_coleccion" --salida "/ruta/a/una_salida_nueva" --pistas crossencoder --agente none
```

Cada carpeta de artículo contiene `paper.pdf` y puede incluir `README.md`, `data/` y `supplements/`. También se puede pasar una colección de carpetas. La salida incluye index.html, los dosieres, collection_report.json y el recibo de ejecución. El comando usa el clasificador NumPy y el recuperador ONNX incluidos, ejecuta en CPU y consume 0 USD de API.

## Estructura del proyecto

| Ruta | Contenido |
|---|---|
| `ejecutar_jurado.py` | Comando de revisión para un artículo o una colección. |
| `motor/` | Ingesta, revisión por artículo, diagnósticos y síntesis de la colección. |
| `motor/verificacion/` | Cálculos estadísticos y reglas para relacionar las cifras con la afirmación completa. |
| `motor/ia/` | Clasificador, recuperación de pasajes y agentes. |
| `modelos/` | Pesos del clasificador, recuperadores ONNX y OCR inglés, con sus manifiestos. |
| `plantillas/` | Visor HTML que acompaña los resultados. |
| `herramientas/` | Evaluación de revisiones y arranque opcional de Qwen. |
| `tests/` | Pruebas de verificación, artículos, modelos e integración. |
| `docs/`, `licenses/` | Documentación técnica, procedencia y licencias de terceros. |

Para usar el agente opcional de Google, consulta la [guía de Gemini](docs/GEMINI.md). El clasificador y el Cross-Encoder se ejecutan localmente con el comando anterior.

## Contrato de verificación

Verified requiere un componente aprobado con la operación ejecutada, el cálculo y la ubicación de los insumos. Un cotejo con resultados publicados puede respaldar un componente. Si queda una inferencia o cláusula sin reproducir, el reclamo queda pendiente. El dossier conserva los cálculos realizados con conteos agregados y declara su alcance.

## Reproducir las pruebas

Desde la raíz del repositorio, usa el mismo entorno de Python.

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m unittest discover -s tests -t . -v
```

Las pruebas se distribuyen por lo que comprueban.

| Carpeta | Contenido |
|---|---|
| `tests/verificacion/` | Cálculos, validación de evidencia y reglas para emitir un veredicto. |
| `tests/articulos/` | Resultados sobre los archivos originales de artículos concretos. |
| `tests/modelos/` | Clasificador, recuperación, lectores y agentes. |
| `tests/integracion/` | Recorrido del jurado, expedientes, diagnósticos y entrega. |

Para ejecutar solo un grupo, cambia `-s tests` por `-s tests/modelos`, por ejemplo. Para revisar únicamente el contrato sintético de `Verified`, usa `.venv/bin/python -m unittest tests.verificacion.test_contrato_verified.VerificationContractTests -v`.

La suite busca los artículos en `../Data/`. Si tienes las colecciones completas en otra ruta, define `DESLINDE_TEST_DATA` con la carpeta que contiene `AI_Robotix_Hackathon_Papers/`, `prueba_externa_20261209/` y `reserva_fisher_20261209/`. Al ejecutar un clon independiente, unittest indica las pruebas omitidas por falta de artículos, modelos opcionales o lanzadores locales. Si configuras explícitamente la ruta de datos, la falta de una colección requerida se informa como error.

El manifiesto SHA256SUMS permite comprobar los archivos con `sha256sum -c SHA256SUMS`. Los créditos de modelos y datos están en [Modelos y fuentes](docs/MODELOS_Y_FUENTES.md).

## Resultados de desarrollo

| Colección | Artículos | Afirmaciones | Verified | Contradicted | Cannot be assessed |
|---|---:|---:|---:|---:|---:|
| Inicial del hackathon | 5 | 73 | 18 | 1 | 54 |
| Vino, eficiencia energética y ondas gravitacionales | 3 | 44 | 15 | 1 | 28 |
| Fisher (Iris), con OCR inglés | 1 | 11 | 8 | 1 | 2 |
| **Total** | **9** | **128** | **41** | **3** | **84** |

Las 324 pruebas técnicas pasaron en el espacio de desarrollo con sus archivos de prueba disponibles. Los cinco artículos iniciales se ejecutaron dos veces y coincidieron los 73 veredictos, sus componentes y sus citas. Las cifras miden cobertura de verificación. La precisión científica requiere adjudicación independiente.

El ZIP de código de GitHub incluye el motor v16, el clasificador NumPy, los recuperadores ONNX y el OCR inglés. Los artículos y los datos de evaluación se suministran por separado. El comando documentado usa CPU y su coste de API es 0 USD.
