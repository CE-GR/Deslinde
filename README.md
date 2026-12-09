# Deslinde · versión oficial v16 revisada

## Ejecutar un artículo o una colección

Desde esta carpeta en Linux, con Poppler instalado (pdftotext y pdftoppm), Tesseract para OCR (se incluye tessdata_fast en inglés para escaneos) y Python 3.14:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-recuperador.txt
.venv/bin/python ejecutar_jurado.py --entrada "/ruta/al/articulo_o_coleccion" --salida "/ruta/a/una_salida_nueva" --pistas crossencoder --agente none
```

La entrada contiene paper.pdf y puede incluir README.md, data/ y supplements/. La salida incluye index.html, los dosieres, collection_report.json y el recibo de ejecución. El comando usa el clasificador NumPy y el recuperador ONNX incluidos, ejecuta en CPU y consume 0 USD de API.

## Contrato de verificación

Verified requiere un componente aprobado con la operación ejecutada, el cálculo y la ubicación de los insumos. Un cotejo con resultados publicados puede respaldar un componente. Si queda una inferencia o cláusula sin reproducir, el reclamo queda pendiente. El dossier conserva los cálculos realizados con conteos agregados y declara su alcance.

## Reproducir las pruebas

Desde la raíz del repositorio, con el entorno anterior preparado, ejecuta la suite completa con:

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

El manifiesto SHA256SUMS permite comprobar los archivos con `sha256sum -c SHA256SUMS`. Los créditos de modelos y datos están en MODELOS_Y_FUENTES.md.

## Resultados de desarrollo

| Colección | Artículos | Afirmaciones | Verified | Contradicted | Cannot be assessed |
|---|---:|---:|---:|---:|---:|
| Inicial del hackathon | 5 | 73 | 18 | 1 | 54 |
| Vino, eficiencia energética y ondas gravitacionales | 3 | 44 | 15 | 1 | 28 |
| Fisher (Iris), con OCR inglés | 1 | 11 | 8 | 1 | 2 |
| **Total** | **9** | **128** | **41** | **3** | **84** |

Las 324 pruebas técnicas pasaron en el espacio de desarrollo con sus archivos de prueba disponibles. Los cinco artículos iniciales se ejecutaron dos veces y coincidieron los 73 veredictos, sus componentes y sus citas. Las cifras miden cobertura de verificación. La precisión científica requiere adjudicación independiente.

El ZIP de código de GitHub incluye el motor v16, el clasificador NumPy, los recuperadores ONNX y el OCR inglés. Los artículos y los datos de evaluación se suministran por separado. El comando documentado usa CPU y su coste de API es 0 USD.
