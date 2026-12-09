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

Instala además requirements-test.txt. La suite de desarrollo usa archivos de pruebas del espacio original en ../Data, incluyendo la colección oficial con los suplementos citados y los artículos externos. En ese espacio se ejecuta con `.venv/bin/python -m unittest discover -s . -v`. Para probar las guardas sintéticas en un directorio independiente usa `.venv/bin/python -m unittest test_contrato_verified.VerificationContractTests`.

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
