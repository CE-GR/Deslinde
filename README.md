# Deslinde

Deslinde reviews scientific claims against a paper, its data, and its supplementary materials. Each finding records its evidence, calculation, scope, and verdict: **Verified**, **Contradicted**, or **Cannot be assessed**.

[Explore the website](https://deslinde-science.pages.dev/) · [Models and sources](docs/MODELS_AND_SOURCES.md) · [Optional Gemini agent](docs/GEMINI.md)

## Review a paper or a collection

The tested environment uses Linux, Python 3.14, Poppler (`pdftotext` and `pdftoppm`), and Tesseract. English OCR data for scanned documents is included.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-retrieval.txt
.venv/bin/python review.py --input "/path/to/paper_or_collection" --output "/path/to/new_output" --retriever crossencoder --agent none
```

Each paper folder contains `paper.pdf` and may include `README.md`, `data/`, and `supplements/`. You can also pass a collection of paper folders. Outputs include `index.html`, per-paper dossiers, `collection_report.json`, and a run receipt. The command runs the included NumPy classifier and ONNX retriever on CPU, with USD 0 in API charges. Local electricity and hardware costs are not priced.

The public interface and documentation are in English. Legacy command-line aliases and JSON verdict fields remain compatible with earlier runs. The `rubric_verdict` field contains the official English verdict. Original paper quotations, source filenames, and evidence locators are preserved verbatim.

## Project structure

| Path | Contents |
|---|---|
| `review.py` | Main command-line entry point for a paper or collection; accepts English and legacy flags. |
| `deslinde_cli.py` | Advanced CLI for fixed Gemini review pilots and extended agent controls. |
| `engine/` | Ingestion, per-paper review, diagnostics, and collection synthesis. |
| `engine/verification/` | Statistical calculations and rules linking results to complete claims. |
| `engine/ai/` | Classifier, passage retrieval, and optional agents. |
| `models/` | Classifier weights, ONNX retrievers, English OCR data, and provenance manifests. |
| `templates/` | HTML report viewer. |
| `tools/` | Review evaluation, optional Qwen installation, and model startup utilities. |
| `tests/` | Verification, paper, model, and integration tests. |
| `docs/`, `licenses/` | Technical documentation, provenance, and third-party licenses. |
| `website/` | React/Vite source for the public presentation website. |

See the [Gemini guide](docs/GEMINI.md) to use Google's optional agent. The default documented command runs the classifier and Cross-Encoder locally.

### Optional local Qwen agent

To install the pinned Qwen3-VL-8B files and compatible llama.cpp runtime, run `python3 tools/install_qwen.py`. This explicit download requires about 6.2 GB and verifies each file with SHA-256. It supports Linux x86_64 with Vulkan; the default review never downloads or starts Qwen. See the [Qwen setup guide](docs/QWEN_SETUP.md). Enable it after installation with `python3 review.py --input /path/to/paper-folder --agent qwen --output output/qwen-review`.

## Verification contract

A **Verified** claim requires an approved component with an executed operation, an auditable calculation, and the location of its inputs. Agreement with a published summary table may support a component. If an inference or clause remains unreproduced, the whole claim remains **Cannot be assessed**. The dossier preserves calculations from aggregate counts and states their limited scope.

The animated website example is illustrative. The Python engine produces actual paper reviews; the website does not run the scientific models in the browser.

## Run the tests

From the repository root, use the same Python environment:

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m unittest discover -s tests -t . -v
```

| Directory | Coverage |
|---|---|
| `tests/verification/` | Calculations, evidence validation, and verdict rules. |
| `tests/papers/` | Results using the original files of specific papers. |
| `tests/models/` | Classifier, retrieval, readers, and agents. |
| `tests/integration/` | Judging workflow, dossiers, diagnostics, and packaging. |

To run one group, replace `-s tests` with, for example, `-s tests/models`. To check the synthetic Verified contract alone:

```bash
.venv/bin/python -m unittest tests.verification.test_verified_contract.VerificationContractTests -v
```

Tests look for papers under `../Data/`. If your complete collections are elsewhere, set `DESLINDE_TEST_DATA` to the directory containing `AI_Robotix_Hackathon_Papers/`, `prueba_externa_20261209/`, and `reserva_fisher_20261209/`. In a standalone clone, unittest reports tests skipped because papers, optional models, or local launchers are unavailable. When you explicitly configure the data directory, a missing required collection is reported as an error.

Run `sha256sum -c SHA256SUMS` to check the tracked file manifest. Model and dataset credits are listed in [Models and sources](docs/MODELS_AND_SOURCES.md).

## Development results

One recorded run on the development workstation reviewed all five starter papers in **108.6 seconds** (21.7 seconds per paper on average) with **USD 0 in API charges**. It used the local classifier and Cross-Encoder on CPU with `--retriever crossencoder --agent none`. This timing includes report generation. Electricity and hardware costs were outside the estimate.

| Collection | Papers | Claims | Verified | Contradicted | Cannot be assessed |
|---|---:|---:|---:|---:|---:|
| Hackathon starter collection | 5 | 73 | 18 | 1 | 54 |
| Wine, energy efficiency, and gravitational waves | 3 | 44 | 15 | 1 | 28 |
| Fisher (Iris), with English OCR | 1 | 11 | 8 | 1 | 2 |
| **Total** | **9** | **128** | **41** | **3** | **84** |

All 324 technical tests in v16.2 passed in the development workspace with its test files available. Two runs of the five starter papers produced identical verdicts, components, and citations for all 73 claims. These figures measure verification coverage. Scientific accuracy requires independent adjudication.

### Documented failure in CancerSEEK

An earlier version incorrectly marked a claim about median sensitivity **Verified**. The verifier reproduced the median and accepted a binomial test from the supplement for the same claim. That test evaluated overall classification accuracy across participants, while the claim concerned median sensitivity across cancer types.

The current verifier checks which quantity the test evaluates. It retains the median calculated from eight cancer types in Table S4 (`A3:M1824`), **70.47%** rounded to **70%**. The supplement describes its accuracy test on page 7. The dossier marks the full claim **Cannot be assessed** because the available test does not establish significance for the median.

The source package includes the v16 engine, NumPy classifier, ONNX retrievers, and English OCR data. Papers and evaluation datasets are supplied separately. Optional large Qwen weights are not bundled. See [English release validation](docs/ENGLISH_RELEASE.md) for checks performed on this update.
