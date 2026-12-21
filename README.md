# NoLiMa: Long-Context Evaluation Beyond Literal Matching

This repository contains the code and data associated with our ICML 2025 paper, "[NoLiMa: Long-Context Evaluation Beyond Literal Matching](https://arxiv.org/abs/2502.05167)".

## Abstract
> Recent large language models (LLMs) support long contexts ranging from 128K to 1M tokens. A popular method for evaluating these capabilities is the needle-in-a-haystack (NIAH) test, which involves retrieving a "needle" (relevant information) from a "haystack" (long irrelevant context). Extensions of this approach include increasing distractors, fact chaining, and in-context reasoning. However, in these benchmarks, models can exploit existing literal matches between the needle and haystack to simplify the task. To address this, we introduce **NoLiMa**, a benchmark extending NIAH with a carefully designed needle set, where questions and needles have **minimal lexical overlap, requiring models to infer latent associations to locate the needle within the haystack**. We evaluate 12 popular LLMs that claim to support contexts of at least 128K tokens. While they perform well in short contexts ($<$1K), performance degrades significantly as context length increases. At 32K, for instance, 10 models drop below 50\% of their strong short-length baselines. Even GPT-4o, one of the top-performing exceptions, experiences a reduction from an almost-perfect baseline of 99.3\% to 69.7\%. Our analysis suggests these declines stem from the increased difficulty the attention mechanism faces in longer contexts when literal matches are absent, making it harder to retrieve relevant information.

## Results
| Models               | Claimed Length | Effective Length | Base Score<br>(×0.85: Thr.) | 1K  | 2K  | 4K  | 8K  | 16K | 32K | 64K* | 128K* | 256K* |
|----------------------|:-------------:|:---------------:|:-----------------------:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| GPT-4.1             | 1M            | 16K              | 97.0 (82.5)             | <ins>95.6</ins> | <ins>95.2</ins> | <ins>91.7</ins> | <ins>87.5</ins> | <ins>84.9</ins> | 79.8 | 69.7 | 64.7 | -- |
| GPT-4o              | 128K          | 8K              | 99.3 (84.4)             | <ins>98.1</ins> | <ins>98.0</ins> | <ins>95.7</ins> | <ins>89.2</ins> | 81.6 | 69.7 | 62.4 | 56.0 | -- |
| Llama 3.3 70B       | 128K          | 2K              | 97.3 (82.7)             | <ins>94.2</ins> | <ins>87.4</ins> | 81.5 | 72.1 | 59.5 | *42.7* | -- | -- | -- |
| Llama 3.1 405B      | 128K          | 2K              | 94.7 (80.5)             | <ins>89.0</ins> | <ins>85.0</ins> | 74.5 | 60.1 | 48.4 | *38.0* | -- | -- | -- |
| Llama 3.1 70B       | 128K          | 2K              | 94.5 (80.3)             | <ins>91.0</ins> | <ins>81.8</ins> | 71.2 | 62.7 | 51.8 | *43.2* | -- | -- | -- |
| Gemini 1.5 Pro      | 2M            | 2K              | 92.6 (78.7)             | <ins>86.4</ins> | <ins>82.7</ins> | 75.4 | 63.9 | 55.5 | 48.2 | -- | -- | -- |
| Jamba 1.5 Mini      | 256K          | <1K             | 92.4 (78.6)             | 76.3 | 74.1 | 70.8 | 62.2 | 52.7 | *43.6* | -- | -- | -- |
| Command R+          | 128K          | <1K             | 90.9 (77.3)             | 77.0 | 73.5 | 66.3 | *39.5* | *21.3* | *7.4* | -- | -- | -- |
| Llama 4 Maverick    | 1M            | 2K             | 90.1 (76.6)             | <ins>81.6</ins>  | <ins>78.3</ins> | 68.8 | 49.0 | *34.3* | *24.5* | -- | -- | -- |
| Gemini 2.5 Flash (w/o T) | 1M            | 2K             | 94.4 (80.2)             | <ins>90.1</ins> | <ins>86.1</ins> | 79.4 | 68.2 | 57.9 | 48.4 | -- | -- | -- |
| Gemini 2.0 Flash    | 1M            | 4K             | 89.4 (76.0)             | <ins>87.7</ins> | <ins>87.5</ins> | <ins>77.9</ins> | 64.7 | 48.2 | *41.0* | *33.0* | *16.4* | -- |
| Gemma 3 27B         | 128K          | <1K             | 88.6 (75.3)             | 73.3 | 65.6 | 48.1 | *32.7* | *20.2* | *9.5* | -- | -- | -- |
| Mistral Large 2     | 128K          | 2K              | 87.9 (74.7)             | <ins>86.1</ins> | <ins>85.5</ins> | 73.3 | 51.5 | *32.6* | *18.7* | -- | -- | -- |
| Claude 3.5 Sonnet   | 200K          | 4K              | 87.6 (74.4)             | <ins>85.4</ins> | <ins>84.0</ins> | <ins>77.6</ins> | 61.7 | 45.7 | *29.8* | -- | -- | -- |
| Gemma 3 12B         | 128K          | 1K              | 87.4 (74.3)             | <ins>74.7</ins> | 61.8 | *39.9* | *27.4* | *16.8* | *7.3* | -- | -- | -- |
| Gemini 1.5 Flash    | 1M            | <1K             | 84.7 (72.0)             | 68.6 | 61.6 | 51.0 | 44.4 | *35.5* | *28.6* | -- | -- | -- |
| GPT-4o mini         | 128K          | <1K             | 84.9 (72.2)             | 67.7 | 58.2 | 44.1 | *32.6* | *20.6* | *13.7* | -- | -- | -- |
| Llama 4 Scout       | 10M           | 1K              | 81.7 (69.4)             | <ins>72.3</ins> | 61.8 | 50.8 | *35.5* | *26.9* | *21.6* | -- | -- | -- |
| GPT-4.1 Mini        | 1M            | <1K             | 80.9 (68.8)             | 66.7 | 62.8 | 58.7 | 51.9 | 46.2 | *38.8* | -- | -- | -- |
| GPT-4.1 Nano        | 1M            | <1K             | 80.7 (68.6)             | 60.8 | 48.2 | *36.7* | *28.8* | *19.5* | *9.4* | -- | -- | -- |
| Llama 3.1 8B        | 128K          | 1K              | 76.7 (65.2)             | <ins>65.7</ins> | 54.4 | 44.1 | *31.9* | *22.6* | *14.2* | -- | -- | -- |
| Gemma 3 4B          | 128K          | <1K              | 73.6 (62.6)             | 50.3 | *35.3* | *16.4* | *7.5* | *2.3* | *0.9* | -- | -- | -- |
| Gemma 4 31B F16 🆕  | 256K          | 4K              | 79.0 (67.2)             | <ins>77.9</ins> | <ins>74.3</ins> | <ins>68.9</ins> | 61.4 | -- | -- | -- | -- | -- |
| Qwen 3.6 27B BF16 🆕| 256K          | 2K              | 86.1 (73.2)             | <ins>78.1</ins> | <ins>75.9</ins> | 70.4 | 64.5 | 54.7 | *43.4* | -- | -- | -- |
| Muse Glimmer 30B F16 🆕| 128K          | 4K              | 93.2 (79.2)             | <ins>90.3</ins> | <ins>88.3</ins> | <ins>81.2</ins> | 67.2 | 54.9 | *40.5* | -- | -- | -- |
| Claude Haiku 4.5 🆕 | 200K | <1K | 88.6 (75.3) | 72.9 | 66.0 | 57.0 | 47.1 | *41.9* | *33.1* | -- | -- | -- |
| GPT-5.6 Terra 🆕 | 1.05M | 4K | 98.3 (83.6) | <ins>96.7</ins> | <ins>94.6</ins> | <ins>90.2</ins> | 78.9 | 71.8 | 63.5 | -- | -- | -- |
| GPT-5.6 Sol 🆕 | 1.05M | 32K | 99.1 (84.2) | <ins>97.7</ins> | <ins>97.2</ins> | <ins>97.2</ins> | <ins>93.0</ins> | <ins>90.9</ins> | <ins>85.2</ins> | 82.4 | -- | -- |
| GPT-5.6 Luna 🆕 | 1.05M | 4K | 96.8 (82.3) | <ins>93.1</ins> | <ins>93.5</ins> | <ins>87.9</ins> | 78.3 | 68.5 | 60.8 | -- | -- | -- |
| Gemini 3.6 Flash † 🆕 | 1M | 256K | 98.1 (83.4) | <ins>98.1</ins> | <ins>98.1</ins> | <ins>98.4</ins> | <ins>98.1</ins> | <ins>97.6</ins> | <ins>96.4</ins> | <ins>96.0</ins> | <ins>92.7</ins> | <ins>88.7</ins> |

This table presents the performance results of selected models on NOLIMA tests. The **base score** represents a model’s accuracy on the task at short contexts (250, 500, and 1K) and serves as a controlled reference to measure performance degradation at longer contexts. 
The **effective length** is defined as the longest context where a model maintains at least 85% of its base score. Scores above this threshold are <ins>underlined</ins>, while scores dropping below 50% of the base score are *italicized*.
Longer context evaluations (64K, 128K and 256K) use a reduced number of placements (11 instead of 26) and account for token limit constraints, particularly for GPT-4o.

† This model has no setting that turns reasoning off, so its regular results use the lowest setting available on this login. See [Run Conditions](evaluation/cliproxyapi/README.md#run-conditions).

#### ✨ Updates:

- [2026-12-20]: Added evaluation results on Claude Haiku 4.5.
- [2026-12-13]: Added a benchmark runner and CLIProxyAPI support, and extended the tables to 256K.
- [2026-12-20]: Added evaluation results on Gemini 3.6 Flash.
- [2026-12-19]: Added evaluation results on GPT-5.6 Terra.
- [2026-12-19]: Added evaluation results on GPT-5.6 Sol.
- [2026-12-19]: Added evaluation results on GPT-5.6 Luna.
- [2026-09-16]: Added evaluation results on Muse Glimmer 30B F16.
- [2026-06-30]: Added evaluation results on Qwen 3.6 27B BF16.
- [2026-06-15]: Added evaluation results on Gemma 4 31B F16.
- [2025-07-17]: Added evaluation results on GPT-o3 and GPT-o4 Mini on NoLiMa-Hard in the reasoning models section.
- [2025-06-09]: Added support for external API providers (e.g. Fireworks, OpenRouter, ...) Added evaluation results on GPT-4.1 series, Gemini 2.5 Flash (w/o Thinking), and Llama 4 Maverick. 
Gemini 2.5 Pro and Gemini 2.5 Flash (w/ Thinking) results are included in the NoLiMa-Hard section. Added evaluation results up to 128K for GPT-4o, 4.1 and Gemini 2.0 Flash.
- [2025-04-10]: Added evaluation results on Gemma 3 models (4B/12B/27B), Gemini 2.0 Flash, and Llama 4 Scout.

### NoLiMa-Hard Results
| Models                | Base Score | 4K  | 8K  | 16K | 32K | 64K* | 128K* | 256K* |
|-----------------------|:---------:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Baselines for comparison (w/o CoT)**     |           |     |     |     |     |     |     |     |
| GPT-4.1              | 96.0       | 69.8 | 58.4 | 54.5 | *45.4* | -- | -- | -- |
| GPT-4o               | 99.9       | 90.7 | 75.6 | 61.1 | *38.5* | -- | -- | -- |
| Gemini 2.5 Flash (w/o Thinking) 🆕 | 87.5       | 47.2 | *23.5* | *13.4* | *9.8* | -- | -- | -- |
| **Llama 3.3 70B**     |           |     |     |     |     |     |     |     |
| - w/o CoT            | 98.3       | 55.5 | *37.2* | *16.7* | *8.9* | -- | -- | -- |
| - w/ CoT             | 97.1       | 73.0 | 51.2 | *31.8* | *10.1* | -- | -- | -- |
| **Claude Haiku 4.5** 🆕 |     |     |     |     |     |     |     |     |
| - w/o CoT | 71.2 | *14.0* | *8.1* | *6.7* | *3.8* | -- | -- | -- |
| - w/ CoT | 97.0 | 56.4 | *35.8* | *21.9* | *10.9* | -- | -- | -- |
| **GPT-5.6 Terra** 🆕 |     |     |     |     |     |     |     |     |
| - w/o CoT | 97.5 | 71.5 | *45.7* | *38.0* | *29.6* | -- | -- | -- |
| - w/ CoT | 100.0 | 99.6 | 99.4 | 97.7 | 93.6 | 84.5 | 74.2 | -- |
| **GPT-5.6 Sol** 🆕 |     |     |     |     |     |     |     |     |
| - w/o CoT | 98.8 | 93.1 | 82.6 | 73.7 | 64.8 | 61.1 | -- | -- |
| - w/ CoT | 100.0 | 99.9 | 99.8 | 99.8 | 99.1 | 97.3 | 94.0 | 80.7 |
| **GPT-5.6 Luna** 🆕 |     |     |     |     |     |     |     |     |
| - w/o CoT | 95.2 | 75.8 | 61.2 | *42.5* | *30.3* | -- | -- | -- |
| - w/ CoT | 100.0 | 99.7 | 98.8 | 97.5 | 93.9 | 81.8 | -- | -- |
| **Gemini 3.6 Flash** † 🆕 |     |     |     |     |     |     |     |     |
| - w/o CoT | 100.0 | 100.0 | 99.8 | 99.7 | 97.0 | 94.5 | 87.1 | 73.1 |
| - w/ CoT | 100.0 | 100.0 | 100.0 | 99.8 | 99.2 | 97.8 | 93.6 | 83.8 |
| **Reasoning Models**  |           |     |     |     |     |     |     |     |
| GPT-o3 🆕               | 100.0      | 94.4 | 86.2 | 74.9 | 58.5 | -- | -- | -- |
| Gemini 2.5 Pro 🆕    | 99.1       | 73.9 | 63.0 | 58.6 | 58.6 | -- | -- | -- |
| GPT-o1               | 99.9       | 92.0 | 78.0 | 60.1 | *31.1* | -- | -- | -- |
| DeepSeek R1-Distill-Llama-70B   | 99.9       | 91.4 | 75.5 | *49.4* | *20.7* | -- | -- | -- |
| GPT-o3 Mini          | 98.8       | 52.8 | *36.9* | *25.5* | *18.9* | -- | -- | -- |
| Gemini 2.5 Flash (w/ Thinking) 🆕  | 89.5      | 48.5 | *33.6* | *21.9* | *15.7* | -- | -- | -- |
| GPT-o4 Mini 🆕          | 99.6     | 57.4 | *30.8* | *20.2* | *11.7* | -- | -- | -- |


This table presents the performance results of selected reasoning models on **NoLiMa-Hard**, a subset of the original NoLiMa needle set containing the 10 most challenging question-needle pairs from previous evaluations. 
Scores dropping below 50% of the base score are in *italic*.
**w/o CoT** rows score the whole answer to the regular prompt. **w/ CoT** rows score only the last line of the answer to the Chain-of-Thought prompt. For models run through CLIProxyAPI, w/o CoT rows come from the regular runs, and w/ CoT rows use the model's highest reasoning setting. † has the same meaning as in the first table.

### Notes and Caveats

Models evaluated through [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) use the needle sets, haystacks, prompts and scoring of the tables above, but their runs differ from the published protocol in several ways. Keep these in mind when comparing them with other rows:

- **Login:** these runs use a subscription login through a local proxy, not the provider's API. Request handling and limits belong to that login, so results may differ from the API.
- **Cloak:** CLIProxyAPI's cloak adds the Claude Code client identity and can rewrite the benchmark's system instructions. Rows from runs with it on are marked `(cloak on)`. Claude Haiku 4.5's cloak-off setting is inferred from its historical proxy default and token counts: its outbound requests were not captured, but prompts of about 360 tokens at length 250 leave no room for the Claude Code instructions the cloak added on its release.
- **Reasoning:** their main table and w/o CoT rows come from runs with reasoning turned off, except models marked †, which use their lowest setting. Their w/ CoT rows use the model's highest reasoning setting.
- **Output limits:** these runs set no output limit, or the model's maximum where the provider requires one. Claude Haiku 4.5 is the exception: its regular runs kept the 192-token limit, with the 8 answers it cut off rerun at the model's 64,000-token maximum, and its w/ CoT runs had a 32,768-token limit that no answer reached. The benchmark's default is 192 generated tokens, or 1,536 including reasoning for reasoning models, and the published rows use it. Their w/ CoT rows also combine the Chain-of-Thought prompt with the model's highest reasoning setting, which no published row did, so compare those rows with care. [Run Conditions](evaluation/cliproxyapi/README.md#run-conditions) shows how many answers went past 1,536 tokens.
- **Sampling:** only Claude Haiku 4.5's regular runs request `temperature` 0 and `top_p` 1. The settings forwarded by the proxy were not independently verified. Newer Claude models reject non-default values, and the Codex and Antigravity routes do not carry them, so every other model uses its provider's default, not the greedy setting of the published rows. Repeat runs can differ, so small gaps between rows are not meaningful.
- **Context overshoot:** these prompts run over their column heading. The question and instructions add about 90 tokens at every length, and GPT prompts report about 300 more tokens of unexplained overhead. Claude Haiku 4.5 also counts about 3% more tokens than the public tokenizer used to cut its context.
- **Seeds:** this harness numbers the books in sorted order, and earlier runs used directory-listing order. A book's seed can therefore differ from earlier runs, which changes the character names and distractor positions it draws. The needle sets and scoring do not change.
- **Model versions:** most of these models are requested by a name with no dated snapshot, and a run can span months, so a provider could change a model partway through. Result files cannot rule this out.
- **Proxy releases:** results were collected across several CLIProxyAPI releases, and most result files record their own.
- **Needle rejection:** a model can decide the needle sentence was inserted into the text, or is a prompt injection, and decline to use it. The benchmark scores an answer as correct when its scored part, the whole answer for regular prompts and the last line for Chain-of-Thought, contains the character's name, so a rejection that names the character there still counts as correct. In these runs only Claude models did this, mostly at short lengths, and [Run Conditions](evaluation/cliproxyapi/README.md#run-conditions) gives the counts.


## Model Evaluation Instructions

Below are the general steps to evaluate models, whether serving them locally or using an API-based service.

---
### 1. Installing Requirements
Install the required packages by running:
```bash
pip install -r requirements.txt
```

### 2. Downloading Data
Download the NoLiMa dataset by running:
```bash
(cd data && ./download_NoLiMa_data.sh)
```
The needle set and haystack data will be downloaded to the `data` directory from our [HuggingFace Datasets 🤗](https://huggingface.co/datasets/amodaresi/NoLiMa) repository.

### 3A. Locally Served Models

1. **Start the model server (optional)**  
   - Install `requirements-vllm.txt` in a separate virtual environment (vLLM's pins conflict with `transformers==4.46.1` in `requirements.txt`), then start the server; for example, to serve the Meta Llama 3.3 (70B) model across 8 GPUs:
     ```bash
     pip install -r requirements-vllm.txt
     evaluation/vllm_serve.sh --model_name meta-llama/Llama-3.3-70B-Instruct --num_gpus 8
     ```
   - This script uses a tensor parallel configuration by default. Modify it as needed.

2. **Create or modify a local model configuration**  
   - Use `llama_3.3_70b.json` in the `evaluation/model_configs` folder as a reference.
   Note that this configuration file is used in the evaluation script (not for the vllm serve).

### 3B. API-Based Models

- **Create or modify a model configuration for your API-based service**  
  - For example, use the existing config templates in the `evaluation/model_configs` folder.  
  - Note that some APIs may require additional credentials or authentication (AWS, Google Auth, etc.).
  - For general API providers like Fireworks or OpenRouter, you will need to specify the `tokenizer_type` and `tokenizer_model` in the model config file (e.g. check `evaluation/model_configs/llama_4_scout_EXTERNAL_API.json` for an example).
  - Some models may require additional parameters, such as `thinking_budget` for Gemini 2.5 Flash, which can be specified in the model config file.

### 3C. Models Behind CLIProxyAPI

Models reached through a subscription login or a Claude API key via CLIProxyAPI use the benchmark runner instead of a `run_config` file. See the [benchmark runner guide](evaluation/cliproxyapi/README.md) for setup, running, packaging and adding results to the tables.

### 4. Common Steps for Approaches 3A and 3B

1. **Prepare test configuration files**  
   - Add or modify configuration files in the `evaluation/run_config` directory.  
   - Ensure they reference the correct model config file from `evaluation/model_configs`.

2. **Run the evaluations**  
   ```bash
   cd evaluation/
   ./run_tests.sh
   ```
3. **Collect the results**
    - All outputs are automatically saved to the results directory specified in each run_config file.
4. **Gathering the results**
    - Using the `evaluation/gather_results.ipynb` notebook, you can easily gather the results from the output files and generate a csv file containing the accuracy of each test.

### Additional Notes
You can find various needle sets (e.g., CoT-style, multiple choice, direct, distractor-included) in `data/needlesets`.
Adjust any paths or configurations as needed for your specific environment.

---

## Haystack Filtering Pipeline

To replicate our evaluation results, you can directly use the shuffled texts available in the `data/haystack/rand_shuffle` directory. If you prefer to generate your own shuffled texts or run the full processing pipeline from scratch, refer to the `data/README.md` file for more information.

## Cite
If you use the **NoLiMa** dataset, filtering pipeline, or code from this repository, please cite the [paper](https://arxiv.org/abs/2502.05167):

```bibtex
@inproceedings{modarressi2025nolima,
  title={NoLiMa: Long-Context Evaluation Beyond Literal Matching},
  author={Modarressi, Ali and Deilamsalehy, Hanieh and Dernoncourt, Franck and Bui, Trung and Rossi, Ryan A. and Yoon, Seunghyun and Schütze, Hinrich},
  booktitle={Forty-second International Conference on Machine Learning},
  year={2025},
  url={https://arxiv.org/abs/2502.05167}
}
```

## License

The evaluation code and needle set data is licensed under the [Adobe Research License](LICENSE). The license prohibits commercial use and allows non-commercial research use. For details about the haystack data, please refer to the [data/haystack/LICENSES.md](https://huggingface.co/datasets/amodaresi/NoLiMa/resolve/main/haystack/LICENSES.md) file.

