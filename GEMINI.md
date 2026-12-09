# Gemini en la auditoría agéntica

El agente es opcional; el comando del jurado lo activa en modo auto solo cuando existe `GEMINI_API_KEY`. El auditor local continúa funcionando sin credenciales. Al activar Gemini, se transmiten al proveedor la afirmación seleccionada, fragmentos del artículo/suplementos, esquemas de tablas y, si el agente lo pide, cinco filas de muestra. Los cálculos sobre el conjunto completo se ejecutan localmente.

**Resultado medido:** [documentación de la entrega](docs/RESULTADOS.md). El piloto real no añadió verificaciones completas.

## Configuración

La clave se lee de `GEMINI_API_KEY`; el modelo puede configurarse con `GEMINI_MODEL`. No se guarda la clave en el código, logs, informes ni petición serializada. `telemetria.json` atribuye tiempo, tokens y estimación de costo a cada artículo; los errores sin uso conocido se señalan. Para establecerla en una terminal Bash sin escribirla en el historial:

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY; echo
export GEMINI_API_KEY
export GEMINI_MODEL=gemini-3-flash-preview
```

El `echo` solo añade un salto de línea; no imprime la clave. Borra la variable con `unset GEMINI_API_KEY` cuando termines.

```bash
python deslinde.py \
  --coleccion /ruta/coleccion \
  --salida output/gemini-nuevo \
  --recuperador bm25 \
  --agente gemini \
  --agente-max-reclamos 3 \
  --agente-max-pasos 4 \
  --agente-max-llamadas 12 \
  --agente-presupuesto-usd 0.5
```

`--agente-reclamo 'paper_id:numero'` fija un reclamo del inventario para una comparación y puede repetirse. Si se omite, selecciona los primeros pendientes en orden del inventario hasta el límite. Esto no representa una revisión de todos los pendientes. Si falta la clave, el auditor registra `skipped_missing_key` y termina localmente. `--sin-ia` es incompatible con activar Gemini.

En esta sesión se comprobó generación con `gemini-3-flash-preview`. Las dos credenciales aportadas autenticaron; `gemini-3.1-pro-preview` respondió HTTP 429 con cuota cero. El programa no habilita facturación ni sustituye modelos silenciosamente. Configurar Pro necesita que el proyecto tenga cuota para ese modelo.

## Herramientas acotadas

| Acción del agente | Ejecución real |
| --- | --- |
| `search_local` | Busca pasajes con BM25 dentro del expediente |
| `read_source` | Lee un fragmento de un identificador registrado |
| `inspect_table` | Devuelve columnas y cinco filas, etiquetadas como muestra |
| `calculate_range` | Valida la propuesta y ejecuta el operador existente de sensibilidad por grupos |
| `review_binomial` | Revisa campos, citas, conteos e hipótesis; si pasan, calcula un valor P condicionado |
| `finish` | Registra un diagnóstico propuesto y datos faltantes |

El agente recibe el resultado de cada herramienta y elige el paso siguiente. No dispone de ejecución libre de código, búsqueda web ni edición de archivos. Los recursos citados se mantienen en una cola separada: el agente no los descarga en esta versión.

## Qué puede cambiar un veredicto

Solo el ejecutor de rangos puede cambiar el veredicto completo, cuando su comprobación independiente cubre toda la oración original. Una cláusula clínica adicional mantiene el pasaje pendiente. Cambios de cifra, fuente, grupos o datos necesarios se comprueban en código. El texto de Gemini, sus propuestas de hipótesis y un contrato binomial admisible no certifican por sí solos una afirmación.

La lectura de tablas es textual y estructurada; este primer agente no adjunta imágenes del PDF. No implementa cualquier análisis propuesto por Gemini. El alcance actual de herramientas ejecutables es limitado y debe ampliarse con validación específica.

## Registros y costo

El informe añade una sección de exploración agéntica por reclamo seleccionado. `agente_gemini.json` resume el modelo solicitado, versión devuelta, consumo, límites y cambios de veredicto. `agente_gemini/*.json` conserva cada propuesta, petición sin cabeceras de autenticación, fuente consultada y resultado de la herramienta.

Los costos son estimaciones con las tarifas estándar publicadas, incluyendo tokens de razonamiento. La facturación real es desconocida: la cuenta puede usar cuota gratuita o descuentos. El límite local reserva el tamaño máximo de salida antes de llamar; no configura un tope en la cuenta de Google. En producción se reintentan hasta dos veces los HTTP 408, 429, 500, 502, 503 y 504, con espera exponencial y jitter, limitada a diez segundos por espera. Los intentos cuentan en el límite global de llamadas. Agotados los reintentos, el informe conserva los resultados locales; errores de transporte también producen una salida local. No se reintentan errores de autenticación. El cliente de bajo nivel mantiene cero reintentos por defecto; el agente de producción configura dos.

[API de generación](https://ai.google.dev/api/generate-content), [salidas estructuradas](https://ai.google.dev/gemini-api/docs/structured-output) y [tarifas](https://ai.google.dev/gemini-api/docs/pricing), consultadas el 8 de diciembre de 2026. El código usa la biblioteca estándar de Python y las dependencias del auditor; no necesita un SDK adicional.
