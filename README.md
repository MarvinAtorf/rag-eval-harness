A 54-variant RAG grid on a German Wikipedia corpus. Swapping the embedding lifts answer correctness from 0.64 to 0.89.

The corpus and the dashboard UI are German. This page is English.

## Result

Hit@k uses the 45 answerable questions. Correctness and faithfulness use all 50.

| | Variant | Hit@k | Correctness | Faithfulness |
| --- | --- | ---: | ---: | ---: |
| Baseline | `fixed_512__minilm__k5__off` | 0.62 | 0.64 | 0.98 |
| Embedding swap | `fixed_512__e5-small__k5__off` | 0.93 | 0.89 | 0.95 |
| Best | `recursive_800__bge-m3__k10__off` | 1.00 | 1.00 | 0.99 |

The embedding swap keeps `fixed_512`, k=5, and the reranker off, and changes MiniLM to multilingual-e5-small. `recursive_800__bge-m3__k10__rerank` ties the best row at correctness 1.00. The dashboard shows the reranker-off variant because its end-to-end latency is lower (747 ms versus 1,286 ms). The baseline takes 750 ms.

## Live demo

https://<your-app>.streamlit.app

## Screenshots

![Overview: baseline, embedding swap, and best variant](docs/img/overview.png)

![Heatmap of chunking and embedding](docs/img/heatmap.png)

![Pareto front of quality against latency](docs/img/pareto.png)

![Retrieval inspector for one question](docs/img/inspector.png)

## How it works

Fifty questions (30 factual, 15 multi-hop, 5 unanswerable) run through the full grid in `configs/experiment.yaml`: 3 chunkers, 3 multilingual embeddings, k of 3, 5, and 10, and a cross-encoder reranker on or off. That is 54 pipelines. The baseline is the tutorial default, `fixed_512` with MiniLM, k=5, reranker off.

Retrieval metrics are computed for every variant. Generation and the judge run only on the shortlist: the strongest variants at each k, plus the baseline and the embedding swap. That is 14 variants and 700 answers. The generator is Claude Haiku. The judge is Claude Sonnet. Embeddings and the reranker run locally.

```mermaid
flowchart LR
  testset[Testset] --> grid[Grid]
  grid --> retrieval[Retrieval filter]
  retrieval --> judge[Judge]
  judge --> dashboard[Dashboard]
```

## Findings

- The embedding dominates. At the same chunking, k, and reranker, MiniLM to e5-small moves Hit@k from 0.62 to 0.93 and correctness from 0.64 to 0.89. The 95% bootstrap intervals do not overlap: Hit@k 0.49–0.76 versus 0.84–1.00, correctness 0.48–0.76 versus 0.80–0.96. The intervals are 1,000 resamples with seed 42.
- Chunking barely moves retrieval once the embedding is fixed. Mean Hit@k across k and the reranker stays inside 0.95–0.96 for e5-small and 0.96–0.97 for bge-m3.
- The reranker is not distinguishable at n=50. Three judged pairs differ only by the reranker. Every paired 95% interval on the correctness difference contains 0, including an exact 0.00 tie at k=10.
- The generator stays faithful on every judged variant. Mean faithfulness is 0.95–1.00, and 0.98 on the baseline. 676 of 700 answers scored 1.0, 21 scored 0.5, and 3 scored 0. The correctness gap is missed context.

## Limitations

- The testset is synthetic. A model drafted questions and answers from the source passages, and the items were then checked. They are not real user questions.
- Several of the best variants sit at correctness 0.99–1.00. The grid no longer separates that top.
- There are 50 questions. A 95% bootstrap of 1,000 draws, with a fixed seed, is the uncertainty. When two intervals overlap, or the interval of a paired difference contains 0, the variants are not distinguishable at this n.
- `llm.temperature` is 0 in the config. The Messages API rejects that field, so the client does not send it. A repeated prompt stays stable because the answer is read from the cache.
- Judge consistency was measured on 10 baseline answers, 3 times each, after the rubric was sharpened. The maximum score spread was 0 for faithfulness, answer relevance, and context recall. Answer correctness spread by 0.5 on q002 only, with raw scores 0, 0, and 0.5.

## Setup

```bash
git clone https://github.com/MarvinAtorf/rag-eval-harness.git
cd rag-eval-harness
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/Home.py
```

The dashboard opens `demo/results.db` when `results/results.db` is absent. On Streamlit Community Cloud, use Python 3.12 and set the main file to `app/Home.py`.

Regenerating the grid needs the full install (`uv sync`), the Wikipedia PDFs in `data/raw`, and `ANTHROPIC_API_KEY`, then `rag-eval retrieval` and `rag-eval run`. `rag-eval export-demo` refreshes the snapshot.

## Project structure

```
rag-eval-harness/
├── app/                     # Streamlit dashboard, German UI
│   ├── Home.py
│   ├── content/             # explainer markdown
│   └── pages/
├── configs/
│   ├── experiment.yaml      # grid, models, paths, prices
│   └── attribution.yaml     # corpus filename → Wikipedia title
├── data/testset.jsonl       # 50 questions
├── demo/results.db          # snapshot the dashboard ships
├── docs/img/                # screenshots
├── src/rag_eval/            # ingest, grid, retrieval, judge, CLI
├── tests/
├── requirements.txt         # dashboard-only, for Streamlit Community Cloud
├── pyproject.toml
├── LICENSE
└── README.md
```

## Cost

Full experiment: about $7.50 in API calls ($0.17 Haiku generation for 700 answers, $7.32 Sonnet judge). Embeddings and reranking run locally. Including development runs, total spend was about $8.

## License

The code is [MIT](LICENSE).

The chunk texts in `demo/results.db` are adapted from German Wikipedia articles under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Citation sections were removed and the articles were split into chunks. Those texts are not covered by the MIT license.

- [Agri-Photovoltaik](https://de.wikipedia.org/wiki/Agri-Photovoltaik) (`Agri-Photovoltaik.pdf`)
- [Batterie-Speicherkraftwerk](https://de.wikipedia.org/wiki/Batterie-Speicherkraftwerk) (`Batterie-Speicherkraftwerk.pdf`)
- [Biogasanlage](https://de.wikipedia.org/wiki/Biogasanlage) (`Biogasanlage.pdf`)
- [Energiewende in Deutschland](https://de.wikipedia.org/wiki/Energiewende_in_Deutschland) (`Energiewende_in_Deutschland.pdf`)
- [Erneuerbare-Energien-Gesetz](https://de.wikipedia.org/wiki/Erneuerbare-Energien-Gesetz) (`Erneuerbare-Energien-Gesetz.pdf`)
- [Geothermie](https://de.wikipedia.org/wiki/Geothermie) (`Geothermie.pdf`)
- [Lithium-Ionen-Akkumulator](https://de.wikipedia.org/wiki/Lithium-Ionen-Akkumulator) (`Lithium-Ionen-Akkumulator.pdf`)
- [Offshore-Windpark](https://de.wikipedia.org/wiki/Offshore-Windpark) (`Offshore-Windpark.pdf`)
- [Photovoltaik](https://de.wikipedia.org/wiki/Photovoltaik) (`Photovoltaik.pdf`)
- [Pumpspeicherkraftwerk](https://de.wikipedia.org/wiki/Pumpspeicherkraftwerk) (`Pumpspeicherkraftwerk.pdf`)
- [Intelligentes Stromnetz](https://de.wikipedia.org/wiki/Intelligentes_Stromnetz) (`Smart_Grid.pdf`)
- [Solarthermie](https://de.wikipedia.org/wiki/Solarthermie) (`Solarthermie.pdf`)
- [Steckersolargerät](https://de.wikipedia.org/wiki/Steckersolargerät) (`Steckersolargeraet.pdf`)
- [Stromnetz](https://de.wikipedia.org/wiki/Stromnetz) (`Stromnetz.pdf`)
- [Wärmepumpe](https://de.wikipedia.org/wiki/Wärmepumpe) (`Waermepumpe.pdf`)
- [Wasserkraft](https://de.wikipedia.org/wiki/Wasserkraft) (`Wasserkraft.pdf`)
- [Wasserstoffwirtschaft](https://de.wikipedia.org/wiki/Wasserstoffwirtschaft) (`Wasserstoffwirtschaft.pdf`)
- [Windenergie](https://de.wikipedia.org/wiki/Windenergie) (`Windenergie.pdf`)
- [Windkraftanlage](https://de.wikipedia.org/wiki/Windkraftanlage) (`Windkraftanlage.pdf`)
