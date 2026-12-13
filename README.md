# Quantize Hugging Face LLMs to GGUF with llama.cpp

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAffan10/LLM-GGUF-Quantization/blob/main/Quantize_LLMs_to_GGUF.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-qwen3.5--2b--llm--gguf-yellow)](https://huggingface.co/SyedAffan/qwen3.5-2b-llm-gguf)

A step-by-step notebook that takes a model from the Hugging Face Hub, converts it to GGUF with [llama.cpp](https://github.com/ggml-org/llama.cpp), quantizes it, runs a quick test with `llama-cli`, and uploads the result back to the Hub.

In the included run, [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) goes from a 3.8 GB F16 GGUF to a 1.27 GB `Q4_K_M` file.

---

## Quick start (Colab)

1. Open the notebook with the **Open in Colab** badge above.
2. Set `model_name` to the model you want, and `methods` to one or more quantization types, for example `['q4_k_m', 'q5_k_m', 'q8_0']`.
3. Run the cells in order.

Notes:

- Gated models (for example Llama) need a Hugging Face login before the download step. For public models, the login is only needed for the upload at the end.
- The test and upload cells point to `Q4_K_M.gguf`. Change the file name there if you quantize to other types.

## What the notebook does

1. Clones llama.cpp and installs the Python dependencies
2. Downloads the model with `huggingface_hub.snapshot_download`
3. Converts it to an F16 GGUF with `convert_hf_to_gguf.py`
4. Builds llama.cpp with CMake
5. Quantizes the F16 file with `llama-quantize`
6. Runs a short prompt with `llama-cli` to check that the file loads and generates
7. Creates a model repo on the Hub and uploads the GGUF file

## Run it locally

```bash
git clone https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

# 1. download the original model
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-2B', local_dir='original_model')"

# 2. Hugging Face format -> F16 GGUF
python llama.cpp/convert_hf_to_gguf.py original_model --outtype f16 --outfile model-F16.gguf

# 3. build only the tools you need (much faster than a full build)
cmake -S llama.cpp -B llama.cpp/build
cmake --build llama.cpp/build --config Release -j --target llama-quantize llama-cli llama-bench

# 4. quantize and try it
llama.cpp/build/bin/llama-quantize model-F16.gguf model-Q4_K_M.gguf Q4_K_M
llama.cpp/build/bin/llama-cli -m model-Q4_K_M.gguf -p "Hello"
```

On Windows with the Visual Studio generator, the binaries are in `llama.cpp/build/bin/Release/`.

---

## Choosing a quantization type

| Type | Size | Perplexity increase | When to use it |
|------|------|---------------------|----------------|
| `Q8_0` | 7.96 GB | +0.0026 | Practically lossless, if it fits in memory |
| `Q6_K` | 6.14 GB | +0.0217 | Very close to the original |
| `Q5_K_M` | 5.33 GB | +0.0569 | High quality with a good size saving |
| `Q4_K_M` | 4.58 GB | +0.1754 | The usual default: good quality for its size |
| `Q4_K_S` | 4.37 GB | +0.2689 | A little smaller than `Q4_K_M` |
| `Q3_K_M` | 3.74 GB | +0.6569 | When memory is tight |
| `Q2_K` | 2.96 GB | +3.5199 | Large quality loss, last resort |

Size and perplexity increase are the reference numbers llama.cpp lists for each type in [`llama-quantize`](https://github.com/ggml-org/llama.cpp/blob/6790357d4f99d81e3ead72b4e7f64e33467d6066/tools/quantize/quantize.cpp#L36-L73), measured on Llama-3-8B. For comparison, the F16 file of an 8B model is about 16 GB. A smaller perplexity increase means the quantized model stays closer to the original. Run `llama-quantize --help` to see every type.

### What the names mean

- **`_K` (k-quants):** weights are stored in super-blocks of 256 values, split into smaller blocks that each get their own scale. This gives better quality per bit than the older `Q4_0` and `Q5_0` formats.
- **`_S`, `_M`, `_L`:** how many tensors get a higher-precision type. `Q4_K_M`, for example, stores most weights as `Q4_K` but keeps part of the `attn_v` and `ffn_down` tensors at `Q6_K` ([llama-quant.cpp](https://github.com/ggml-org/llama.cpp/blob/6790357d4f99d81e3ead72b4e7f64e33467d6066/src/llama-quant.cpp#L659-L705)).
- **`Q4_K_L`, `Q5_K_L`:** these are not llama.cpp types. You can get a similar result by keeping the embedding and output tensors at higher precision, with `--token-embedding-type q8_0 --output-tensor-type q8_0`.
- **`IQ` types** go below 3 bits per weight. `IQ1_*`, `IQ2_*` and `IQ3_XXS` need an importance matrix: compute it with `llama-imatrix` on some sample text, then pass it to `llama-quantize --imatrix`.

### Measure speed on your hardware

Tokens per second depend on your CPU or GPU, so measure it rather than relying on a table:

```bash
llama.cpp/build/bin/llama-bench -m model-Q4_K_M.gguf
```

---

## Pre-quantized model

[SyedAffan/qwen3.5-2b-llm-gguf](https://huggingface.co/SyedAffan/qwen3.5-2b-llm-gguf) has the `Q4_K_M` file produced by this notebook. llama.cpp can download and run it directly:

```bash
llama-cli -hf SyedAffan/qwen3.5-2b-llm-gguf --hf-file Q4_K_M.gguf
```

Or download it yourself:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download("SyedAffan/qwen3.5-2b-llm-gguf", "Q4_K_M.gguf")
print(path)
```

---

## Resources

- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [`llama-quantize` documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
- [GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)

## License

This project is open source and available under the MIT License.
