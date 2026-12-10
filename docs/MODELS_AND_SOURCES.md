# Models, algorithms, and sources

## Judging profile

| Component | Identity | Purpose |
|---|---|---|
| Sentence classifier | `l2_multinomial_lbfgs_pubmed20k_csabstruct_v2` | Multinomial L2 logistic regression; 45,000 TF-IDF n-grams and 22 features; NumPy inference. |
| Default local retrieval | BM25 top-30 + `cross-encoder/ms-marco-MiniLM-L6-v2` ONNX | Rank evidence leads; does not decide verdicts. |
| Optional local retrieval | `sentence-transformers/all-MiniLM-L6-v2` ONNX | Embeddings with `--retriever minilm`; does not decide verdicts. |
| Verification | Included Python modules, NumPy, and SciPy | Repeat implemented calculations and check conditions. |
| Optional API provider | Google Gemini API, `gemini-3-flash-preview` | Bounded agent enabled with `GEMINI_API_KEY`; requested model and returned version are recorded per run. |

Classifier weights occupy 857,359 bytes. `modelos/clasificador/modelo_jurado.sha256.json` pins their hashes together with metadata. `telemetria.json` records the exact Python and library versions used. The judging command checks model hashes before execution.

## Classifier training

PubMed 20k RCT contributed 179,790 training sentences and CSAbstruct 7,860: 187,650 in total, plus 144 synthetic editorial-text anchors. Development compared logistic regression with an MLP; the distributed weights belong to logistic regression. Search metadata, splits, and results are in `modelos/clasificador/modelo_oraciones.json`; training code is in `motor/ia/entrenar_clasificador.py`.

Official test results influenced later iterations. Consequently, stored classification metrics are exploratory. Finding-identification F1 does not measure scientific-verdict accuracy. Lexical contamination screening cannot detect all paraphrases or contamination in pretrained models.

| Source | Credit and access | Documented rights |
|---|---|---|
| PubMed 20k RCT | Dernoncourt and Lee, IJCNLP 2017; https://github.com/Franck-Dernoncourt/pubmed-rct | The authors do not identify a clear dataset license; some abstracts may be copyrighted. The corpus is not redistributed in this package. |
| CSAbstruct | Cohan et al., EMNLP 2019; https://huggingface.co/datasets/allenai/csabstruct | The dataset card declares Apache-2.0; this alone does not establish all rights over each original abstract. The corpus is not redistributed. |

Public availability does not automatically grant permission for every use. This release documents these uncertainties; the code's MIT license does not remove them.

## Models and corpora evaluated during development

The source package does not require Qwen. The developer workstation's `qwen` mode uses the installed 8B model as a bounded text tool agent. Enabling it is not claimed to improve scientific accuracy.

| Model | Recorded version or revision | Use and result |
|---|---|---|
| Qwen2.5 | `qwen2.5:1.5b`, local Ollama | Selection/reading baseline. The historic tag does not establish an exact reproducible digest here. Not used by the judging command. |
| Qwen3-VL-4B-Instruct | revision `1cd86afb9a95c410a6038ab3b40d8b578c892266`, Q4_K_M, F16 projector | Reading/statistical-proposal pilot; count and hypothesis errors were observed. |
| Qwen3-VL-8B-Instruct | revision `f982a07559d4a2f6c8744d840bf6fccab30eea96`, Q4_K_M, F16 projector | Reading/transcription pilots; also the workstation launcher's local agent. Proposes actions; the deterministic contract controls verdict changes. |
| llama.cpp | `b12977`, local Vulkan | Runtime for optional VL readers. |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a`, quantized ONNX | Rank local leads; the older lightweight package substitutes BM25 without changing verdicts. |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, quantized ONNX | Experimental retrieval. |
| Local QASPER reranker | schema `qasper_reading_v1`; weight hash `7a535c5b5dd09626de741e01ac577e09309876201fce9384fbf870a8bdf85d0b` | Not approved as default: improvement over the existing retriever was not demonstrated. |

Optional model sources are the Qwen, sentence-transformers, and cross-encoder repositories on Hugging Face, and https://github.com/ggml-org/llama.cpp. Development installers record revisions and file SHA-256 hashes. Large weights are not redistributed in the source ZIP.

SciFact (https://github.com/allenai/scifact, declared CC-BY-NC-2.0) was used in a development retrieval benchmark; it does not feed verdicts or the distributed classifier weights. QASPER (https://github.com/allenai/qasper-dataset) was used for an experimental reranker. Manual SEM-TAB-FACTS was prepared as a reading task; SciTab was reserved for separate evaluation and Evidence Inference was catalogued. Preparing or downloading a corpus does not demonstrate system improvement. None of these corpora is treated as evidence about the competition's five papers or included in the ZIP.

Development assistance included AI coding tools (Codex/OpenAI and material supplied by the participant). Versions of historical tools that were not recorded remain unknown. Base inference is local and identified by hashes; the optional API records its provider and returned version.

## API pilot on December 8, 2026

Google `gemini-3-flash-preview` ran on three unresolved claims without adding fully verified claims. `gemini-3.1-pro-preview` returned HTTP 429 with zero quota and produced no scientific review. No new weights were trained. Additional configurable models listed in `motor/ia/gemini_cliente.py` are not considered evaluated merely because they are enumerated.

## Local activation

The workspace launcher `./ejecutar_deslinde.sh` runs the classifier and Cross-Encoder on CPU, plus local Qwen3-VL-8B for compatible unresolved claims, up to five claims and twelve calls. `--modo local` omits Qwen; `--modo ligero` uses the previous lightweight BM25 delivery; `--modo gemini` requests Google's agent with an environment key. This workspace-only launcher and large Qwen weights are not required for a standalone clone: use `review.py` as documented in the README.

The experimental visual reader remains separate from the agent, which works with extracted text. The viewer and receipt record local inference and tokens separately from API tokens.

## OCR for scanned pages

The reader uses Poppler and Tesseract. If system English data is unavailable, low-text pages can use the bundled `eng.traineddata` from tessdata_fast under Apache-2.0, revision `87416418657359cb625c412a48b6e1d6d41c29bd`. The weight, license, and hash are in `modelos/ocr/`. Text extraction runs on CPU. [Model source](https://github.com/tesseract-ocr/tessdata_fast/tree/87416418657359cb625c412a48b6e1d6d41c29bd).
