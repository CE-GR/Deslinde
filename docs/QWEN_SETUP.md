# Optional Qwen setup

The main Deslinde review runs without Qwen. Installing Qwen is an explicit, optional step; the normal command never downloads model files.

## Install and check

From the repository root on Linux x86_64 with a working Vulkan driver:

```bash
python3 tools/install_qwen.py
python3 tools/install_qwen.py --check
python3 review.py --input /path/to/paper-folder --agent qwen --output output/qwen-review
```

Replace `/path/to/paper-folder` with the directory containing one paper and its optional `data/` and `supplements/`. Use a new output directory for each run. Qwen is requested explicitly with `--agent qwen`; omitting that option leaves the default local review unchanged.

The installer places files under the ignored `models/qwen/` directory. It downloads the official Qwen3-VL-8B-Instruct Q4_K_M model and F16 vision projector (about 6.19 GB combined). If the compatible llama.cpp b12977 runtime is not already present, it downloads the additional 36.5 MB Vulkan runtime. It resumes interrupted downloads and accepts files only after the pinned size and SHA-256 match. The extracted model needs additional disk space while the download is in progress.

The optional model is fetched from Qwen's official [GGUF repository](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) at a pinned revision. The runtime is fetched from the [llama.cpp b12977 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12977). The Qwen model card declares Apache-2.0; see its repository for the license and usage terms.

The installer itself uses only Python's standard library. Running the default Cross-Encoder review also requires `requirements-retrieval.txt`, as shown in the main README; to use the lightweight retriever instead, add `--retriever bm25` to the review command. The local agent proposes bounded review actions; the deterministic verifier still controls scientific verdicts. Qwen is used on extracted text and is not claimed to improve accuracy.
