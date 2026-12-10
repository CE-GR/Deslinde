# English interface update

This update translates the public website, README, model/source documentation, Gemini guide, CLI help and status messages, and the report viewer. Generated report narratives use an English presentation catalog after the verifier has completed its decisions.

## v16.3.2 language patch

- Translated remaining mixed-language metric labels and nested diagnostic details in Markdown, JSON, and HTML reports.
- Translated CLI error messages and removed legacy Spanish flag names from command help. Legacy flags still work for existing scripts.
- Regenerated the starter, external-paper, and Fisher example reports. Their claim counts, verdicts, citations, components, and numerical calculation values match the preceding release.
- No scientific verification rules or model weights changed.

## v16.3.3 repository naming

- Renamed the repository's Spanish directory names to English: `engine/`, `models/`, `templates/`, and `tools/`.
- Renamed nested directories to `ai/`, `verification/`, `classifier/`, `retrieval/`, and English test groups.
- Renamed the optional dependency file to `requirements-retrieval.txt` and updated imports, model paths, test paths, and documentation.
- Kept model weights, scientific logic, source quotations, and CLI behavior unchanged.

## v16.3.4 executable naming

- Replaced Spanish-named public and auxiliary command-line scripts with English names: `review.py`, `deslinde_cli.py`, `tools/evaluate_review.py`, and `tools/start_qwen_vl_8b.py`. Renamed the training module to `engine/ai/train_classifier.py`.
- Renamed workspace launchers to `run_deslinde.sh` and `open_demo.sh`; updated command references, tests, runtime provenance, and checksums.
- Kept `Deslinde` as the product name and retained legacy Spanish CLI flag aliases for existing workflows. Scientific rules, model weights, and report contents were not changed.

## v16.3.5 complete English paths

- Renamed remaining Python modules, verification modules, test modules, the HTML template, and model metadata/artifacts to English filenames. The model weight bytes remain unchanged.
- Updated all Python imports, runtime provenance paths, metadata references, launcher docs, and model manifests. Retained the official paper evidence paths and source quotations verbatim.
- The public CLI, model folders, source modules, test paths, model assets, and Git commit subjects now use English names.

## v16.3.6 benchmark utility interface

- Translated the optional reviewer-kit evaluator's CLI, errors, HTML report, and output filenames to English. Original input labels and supplied evidence files remain intact.

## v16.3.7 optional Qwen installer

- Added an explicit downloader for the official Qwen3-VL-8B Q4_K_M model, F16 projector, and pinned llama.cpp Vulkan runtime. It resumes downloads, checks pinned sizes and SHA-256 hashes, and writes only under the ignored `models/qwen/` directory.
- Added `--check`, setup documentation, and runtime-manifest compatibility for fresh installations and the earlier workstation layout. Qwen remains opt-in; the normal review command does not download or start it.
- The local Qwen installation was checked against the pinned revision and file hashes. The full test suite was not run for this optional setup addition.

## Website walkthrough video

- Added the participant's 90-second product walkthrough to the English website with native playback controls, responsive layout, and a poster frame.
- Re-encoded the source to H.264 at 720p and 30 fps (about 2.8 MB) for faster playback. The original video remains outside the repository.
- This website-hosted MP4 is separate from the Kaggle Writeup media gallery, which requires YouTube-hosted videos.

## Compatibility and evidence

- `review.py` accepts English flags. Legacy command aliases remain supported for backward compatibility.
- Internal verification objects and legacy JSON verdict fields are preserved. The official `rubric_verdict` values remain `Verified`, `Contradicted`, and `Cannot be assessed`.
- Original claims, quotations, excerpts, source paths, table columns, evidence citations, and model weights retain their original content.
- The presentation layer does not calculate results, select evidence, modify verdicts, or send data to a translation API.
- Four regression tests check English output, old/new command compatibility, source preservation, and unchanged numerical values.

## Website

The React/Vite/GSAP source is included in `website/`. It uses the original Deslinde logo, keeps the desktop/mobile layout, and labels the animated synthetic example as an illustrative demo. Historical v16.2 development figures remain attributed to that version.

Production website: https://deslinde-science.pages.dev/

## v16.3.1 validation record

- Full suite: **328 tests passed** (102.847 seconds on the development workstation).
- The four English-presentation tests also passed again after final wording refinements.
- Real CLI runs reproduced all **128 claims** across nine papers: **41 Verified, 3 Contradicted, 84 Cannot be assessed**.
- Compared every claim's text, verdict, source citation, evidence citations, component count/verdict/evidence level, and numerical sequences in calculations against the frozen reports. All matched.
- Website production build passed. Browser automation was unavailable in this session, so responsive layout was retained but not visually rechecked.

| Collection | Claims | Verified | Contradicted | Cannot be assessed |
|---|---:|---:|---:|---:|
| Starter papers | 73 | 18 | 1 | 54 |
| External papers | 44 | 15 | 1 | 28 |
| Fisher (Iris) | 11 | 8 | 1 | 2 |

These are development coverage figures, not an independent assessment of scientific accuracy. Original v16.2 tags and benchmark outputs remain unchanged.
