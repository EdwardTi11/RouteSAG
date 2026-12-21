# RouteSAG 🌿🤖
### Route-Based System for Agentic Generation

**RouteSAG** is a lightweight hybrid AI assistant that combines **TF-IDF + Logistic Regression query routing**, local Qwen3 inference, and live **DuckDuckGo** search.

It automatically determines whether a query can be answered locally or requires up-to-date web information.

## 📐 Architecture

```text
                 User Query
                     |
                     v
          [model_design/router.py]
                     |
              TF-IDF Vectorizer
                     |
                     v
             Logistic Regression
                     |
                     v
               Route Decision
                /         \
               v           v
            STATIC       SEARCH
               |           |
               |    [model_design/search.py]
               |           |
               +-----+-----+
                     |
                     v
          [model_design/model.py]
                 Local Qwen3
                     |
                     v
                Final Answer
```

### Project Structure

```text
RouteSAG/
├── evaluation/
│   ├── evaluate.py
│   └── FreshQA_v042126.csv
├── model_design/
│   ├── model.py # GGUF initialization
│   ├── router.py # TF-IDF + Logistic Regression routing
│   └── search.py # DuckDuckGo search integration
├── models/
│   └── Qwen3-4B-Q4_K_M.gguf
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## 🚀 Installation

**Requirements:**
- Python 3.10+
- [uv](https://astral.sh?utm_source=chatgpt.com) package manager
- Compatible GGUF model
- Internet connection for web searches

**1. Clone the repository**

```bash
git clone [https://github.com/EdwardTi11/RouteSAG.git](https://github.com/EdwardTi11/RouteSAG.git)
cd RouteSAG
```

**2. Install dependencies**

This creates a `.venv` virtual environment and installs exact dependency versions from `uv.lock`:

```bash
uv sync
```

**3. Add your model**

Place your GGUF model in `models/`:

```text
models/
└── Qwen3-4B-Q4_K_M.gguf
```

**4. Run RouteSAG**

```bash
uv run python main.py
```

## 📊 Router Evaluation

The v2.0 router was evaluated on **500 questions from the FreshQA TEST split** on an Intel Core i5 CPU to assess whether queries require local inference (`static`) or external web search (`search`).

The v1.0 benchmark was run using two NVIDIA T4 GPUs. Since v1.0 and v2.0 were evaluated on different hardware, their latency measurements are not a controlled comparison.

**[📓 Run the RouteSAG v1.0 LLM Evaluation on Kaggle](https://www.kaggle.com/code/edwardtitov/routesag-evaluation)**\

### Evaluation Methodology

Expected routes were assigned using FreshQA's `fact_type` and `effective_year` metadata:

- `never-changing` → `static`
- `fast-changing` → `search`
- `slow-changing` → `static` if the effective year is before 2025; otherwise `search`

The 2025 threshold serves as an operational approximation of the model's knowledge boundary.

The v2.0 router was trained on non-TEST dataset entries, with the TEST split reserved for evaluation.

### Running the Evaluation

From the project root:

```bash
uv run python evaluation/evaluate.py
```

### Overall Results — v2.0

| Metric | Result |
| --- | --- |
| Accuracy | **73.60%** |
| Macro F1 (static/search) | **0.6808** |
| Search precision | 63.49% |
| Search recall | 48.19% |
| Invalid prediction rate | **0.00%** |
| Median router latency | **0.615 ms** |

### Accuracy by Question Category

| Category | Accuracy |
| --- | --- |
| Fast-changing | 53.79% (71/132) |
| Never-changing | 92.02% (173/188) |
| Slow-changing | 68.89% (124/180) |

### Confusion Matrix

| Expected Route | Predicted Static | Predicted Search | Invalid |
| --- | --- | --- | --- |
| Static | 288 | 46 | 0 |
| Search | 86 | 80 | 0 |

### Version Comparison

| Metric | v1.0 (LLM) | v2.0 (TF-IDF + LR) |
| --- | --- | --- |
| Accuracy | 61.60% | **73.60%** |
| Macro F1 | 0.6154 | **0.6808** |
| Search precision | 45.86% | **63.49%** |
| Search recall | **86.75%** | 48.19% |
| Median router latency | 3.357 s | **0.615 ms** |

The v2.0 router improves benchmark accuracy and search precision while substantially reducing routing latency. However, it has lower search recall, meaning it misses more questions that should be routed to web search.

The v1.0 LLM router favors search coverage, while v2.0 makes more conservative routing decisions.

These results reflect performance on the FreshQA benchmark and should not be interpreted as proof of general superiority across all query types.

### Limitations

- **Dataset limitations:** FreshQA's metadata provides proxy labels rather than definitive routing decisions, and its questions may not represent all real-world queries.
- **Routing limitations:** Lower search recall means some questions requiring current information may be classified as static. Slow-changing questions also remain challenging due to their temporal nature.
- **Generalization:** The classifier learns patterns from its training data and may perform differently on queries outside that distribution.

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for details.