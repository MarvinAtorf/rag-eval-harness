# rag-eval-harness – Projekt-Specs

> **Ziel:** Ein Tool, das verschiedene RAG-Strategien (Chunking, Embedding, Top-k, Reranker) systematisch gegeneinander testet, mit Metriken bewertet, die Unterschiede visuell in Streamlit darstellt und **mit den eigenen Daten belegt, warum dieser Ansatz besser ist als Default-Einstellungen**.
>
> **Repo:** `rag-eval-harness` · **Package:** `rag_eval` · **IDE:** Cursor
> **Zeitrahmen:** 3 Tage (realistisch 2–2,5). Stretch Goals für übrige Zeit.

---

## 1. Scope

**In Scope**
- Eigenes Testset aus eigenen Dokumenten (LLM-generiert, ca. 50 Fragen)
- Grid aus Pipeline-Varianten, konfiguriert über `experiment.yaml`
- Retrieval-Metriken (ohne LLM) + Generierungs-Metriken (LLM-as-Judge)
- Baseline-Vergleich („Tutorial-Default“ vs. beste Variante)
- Ergebnisse in SQLite, Streamlit-Dashboard inkl. Methodik-Seite
- README mit echten Ergebnissen

**Out of Scope**
- Produktiver Chatbot / Chat-UI
- Deployment über Streamlit Community Cloud hinaus, Auth, Multi-User
- Fine-Tuning

---

## 2. Tech-Stack

| Bereich | Wahl | Grund |
|---|---|---|
| Sprache / Env | Python 3.12, `uv` | stabil für ML-Stack, Streamlit-Cloud-kompatibel |
| Vector Store | Chroma (persistent, 1 Collection pro Index) | kein Server nötig |
| Embeddings | `sentence-transformers` (lokal) | kostenlos, Mac-tauglich |
| Reranker | Cross-Encoder `BAAI/bge-reranker-base` | Standard, lokal |
| LLM (Generierung + Judge) | `claude-haiku-5-5` (Generator), `claude-sonnet-5-5` (Judge) | günstig/schnell bzw. unabhängiger Bewerter |
| Structured Output | Pydantic | Judge-Antworten validieren |
| Cache | `diskcache` | LLM-/Embedding-Calls nur einmal bezahlen |
| Storage | SQLite | einfach, direkt im Dashboard lesbar |
| Dashboard | Streamlit + Plotly | reines Analyse-Dashboard, schnell gebaut, kostenloser Live-Link |
| CLI | Typer + Rich | Fortschritt, Tabellen |
| Config | YAML + Pydantic | Grid ohne Code-Änderung anpassen |
| Qualität | Ruff, pytest, pre-commit | Lint/Format/Tests vor jedem Commit |

### Startgrid
- Chunking: `fixed_512` (size 512, overlap 0), `recursive_800` (size 800, overlap 100), `semantic` (breakpoint_threshold 0.8)
- Embedding: `minilm` (paraphrase-multilingual-MiniLM-L12-v2), `e5-small` (intfloat/multilingual-e5-small), `bge-m3` (BAAI/bge-m3)
- Top-k: 3, 5, 10
- Reranker: an / aus

→ 3 × 3 × 3 × 2 = **54 Varianten**

**Baseline (fest in Config):** `fixed_512__minilm__k5__off` – entspricht typischen Tutorial-Defaults.

### Kostenregel
- Nur **9 Indizes** bauen (Chunking × Embedding).
- Top-k und Reranker sind Post-Processing: `k_max = 10` (mit Reranker 20) abrufen, danach slicen bzw. reranken.
- Generierung + Judge nur für **Top-N** Varianten nach Retrieval-Metriken (Default 12) **plus Baseline**.

---

## 3. Projektstruktur

```
rag-eval-harness/
├── .github/
│   └── pull_request_template.md
├── .cursor/rules/
│   └── project.mdc
├── configs/
│   └── experiment.yaml
├── data/
│   ├── raw/                     # source documents (gitignored)
│   └── testset.jsonl
├── src/rag_eval/
│   ├── config.py
│   ├── ingest.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── index.py
│   ├── retrieval.py
│   ├── testset.py
│   ├── generation.py
│   ├── judge.py
│   ├── metrics.py
│   ├── runner.py
│   ├── storage.py
│   ├── cache.py
│   └── cli.py
├── app/
│   ├── Home.py                  # overview + baseline vs best
│   ├── content/                 # markdown texts for methodology/explainers
│   └── pages/
│       ├── 1_Methodik.py
│       ├── 2_Heatmap.py
│       ├── 3_Pareto.py
│       ├── 4_Strategie_Vergleich.py
│       ├── 5_Chunk_Viewer.py
│       └── 6_Retrieval_Inspector.py
├── demo/results.db              # committed snapshot for the dashboard
├── results/                     # results.db (gitignored)
├── tests/
├── .pre-commit-config.yaml
├── pyproject.toml
├── SPECS.md
└── README.md
```

> Erklärtexte liegen als Markdown in `app/content/`, nicht hartcodiert im Python-Code – so bleiben sie leicht editierbar.

---

## 4. Datenmodelle (Konzept)

**TestItem** (`testset.jsonl`)
- `question_id`, `question`, `ground_truth_answer`
- `source_doc`, `source_passage`, `passage_start`, `passage_end`
- `question_type`: `factual` | `multi_hop` | `unanswerable`
- `evidence_spans`: Liste von `{start, end}`, absolute Offsets im bereinigten Dokument, eine Spanne pro Stützzitat; leer bei `unanswerable`. Jede Spanne entspricht exakt ihrem Zitat.

**Variant**
- `variant_id` (z. B. `recursive_800__e5-small__k5__rerank`)
- `chunking`, `embedding`, `top_k`, `reranker`, `is_baseline`

**SQLite-Tabellen**
- `runs`: `run_id`, `timestamp`, `config_hash`, `git_commit`, `notes`
- `variants`: `variant_id`, `chunking`, `embedding`, `top_k`, `reranker`, `is_baseline`
- `retrieval_results`: `run_id`, `variant_id`, `question_id`, `retrieved_chunk_ids`, `scores`, `hit`, `rank_of_hit`, `latency_ms`
- `generation_results`: `run_id`, `variant_id`, `question_id`, `answer`, `faithfulness`, `answer_relevance`, `context_recall`, `judge_reasoning`, `tokens_in`, `tokens_out`, `cost_usd`, `latency_ms`
- `chunks`: `index_id`, `chunk_id`, `doc`, `start_char`, `end_char`, `text`

---

## 5. Milestones

### M0 – Setup (≈ 1 h)
**Branch:** `chore/m0-project-setup`
- [ ] Repo `rag-eval-harness` auf GitHub anlegen, `main` als Default
- [ ] `uv init`, Ordnerstruktur, `pyproject.toml` mit CLI-Entry-Point
- [ ] Ruff + pytest + pre-commit einrichten
- [ ] `experiment.yaml` mit Startgrid + Baseline, Pydantic-Config-Klasse
- [ ] `.env.example`, `.gitignore` (`data/raw`, `results`, `.env`, `.cache`)
- [ ] `.cursor/rules/project.mdc` und PR-Template anlegen (siehe Abschnitt 7 + 8)
- [ ] 15–30 Dokumente in `data/raw` (am besten deutsch)

**DoD:** `uv run rag-eval --help` läuft, Config wird geladen und validiert, pre-commit läuft grün.

---

### Tag 1 – Daten & Retrieval

#### M1 – Ingest & Chunking
**Branch:** `feat/m1-ingest-chunking`
- [x] Dokumente laden (PDF via PyMuPDF, Markdown/Text direkt), Bereinigung
- [x] 3 Chunking-Strategien als Registry (`name -> function`)
- [x] Jeder Chunk speichert `start_char` / `end_char`; es gilt immer `chunk.text == document.text[start_char:end_char]`
- [x] Chunks in `chunks`-Tabelle schreiben
- [x] Tests: Offsets konsistent, Chunks decken das Dokument lückenlos ab (bzw. mit definiertem Overlap)

**DoD:** Pro Strategie werden Anzahl Chunks, Ø-Länge, Min/Max ausgegeben.

#### M2 – Testset-Generierung
**Branch:** `feat/m2-testset-generation`
- [x] Zufällige Passagen ziehen (unabhängig vom Chunking!)
- [x] LLM erzeugt Frage + Ground-Truth (Pydantic-validiert)
- [x] ca. 10 % `unanswerable`-Fragen
- [x] Evidence-Spans: `{start, end}` absolut im bereinigten Dokument, eine Spanne pro Stützzitat, leer bei `unanswerable`
- [x] Fragen in eigenen Worten (`max_shared_ngram`) und ohne Blocklist-Verweise
- [x] Keine Zitat-Wiederholung (`max_evidence_word_overlap`), Antworten im Zitat geerdet (`min_answer_grounding`), keine Tabellenpassagen
- [x] `rag-eval testset --force` schreibt eine vorhandene Datei neu
- [x] 10 Fragen manuell prüfen, schlechte entfernen
- [x] Speichern als `testset.jsonl`

**DoD:** ≥ 50 geprüfte Fragen mit `source_passage` und Positionsangaben.

#### M3 – Indizes, Retrieval & Baseline
**Branch:** `feat/m3-retrieval-metrics`
- [x] 9 Chroma-Collections bauen, Embeddings gecacht
- [x] Retrieval mit `k_max`, Slice auf 3/5/10
- [x] Reranker-Pfad: `k=20` → Cross-Encoder → Top-k
- [x] **Hit-Definition:** Ein abgerufener Chunk ist ein Treffer, wenn er mindestens `hit_overlap_threshold` eines Evidence-Spans abdeckt. Bei `multi_hop` zusätzlich Evidence-Recall (Anteil der Spans, die das Top-k abdeckt).
- [x] Metriken: `Hit@k`, `MRR`, Latenz. Items vom Typ `unanswerable` gehen nicht in Hit@k und MRR ein.
- [x] Baseline-Variante wird immer mitgeführt und markiert
- [x] Tests für `hit@k` und `MRR` mit Mini-Beispielen

**DoD:** `rag-eval retrieval` läuft für alle 54 Varianten, Ranking-Tabelle inkl. Baseline-Position wird ausgegeben.

---

### Tag 2 – Generierung & Bewertung

#### M4 – Antwortgenerierung
**Branch:** `feat/m4-answer-generation`
- [x] Einheitlicher Prompt: Frage + Kontext → Antwort, sonst „nicht im Kontext“
- [x] Tokens, Kosten, Latenz pro Call erfassen
- [x] Alle LLM-Calls über Cache (Key = Prompt-Hash + Modell)

**DoD:** 50 Antworten für eine Variante; zweiter Lauf kostet 0 €.

#### M5 – LLM-as-Judge
**Branch:** `feat/m5-llm-judge`
- [x] Ein Sonnet-Call pro Antwort. `JudgeScores` mit Faithfulness, Answer Relevance, Context Recall und Answer Correctness. Begründung vor dem Score, Stufen 0, 0.5 oder 1.
- [x] Ablehnungsregeln im Code: korrekte Ablehnung einer unbeantwortbaren Frage setzt alle Metriken auf 1. Sonst überschreibt der Code nur die Metriken, die die Regel festlegt.
- [x] Cache mit True-vs-billed-Kosten. `rag-eval judge --consistency 10` misst die maximale Score-Spanne über 3 Wiederholungen.
- [x] **DoD:** Für 10 manuell geprüfte Beispiele liefert der Judge plausible Scores.

#### M6 – Runner & Storage
**Branch:** `feat/m6-experiment-runner`
- [x] `rag-eval run [--n-per-k 4] [--yes]`: neuesten Retrieval-Lauf wiederverwenden, wenn der Retrieval-Hash passt, sonst Retrieval zuerst. Auswahl ist `select_top_variants(n_per_k)` plus Baseline plus `runner.extra_variants`, jeweils einmal.
- [x] asyncio + Semaphore (`runner.max_concurrency`). Backoff bei Rate-Limit, HTTP 500/502/503 und Verbindungs-/Timeout-Fehlern, höchstens 5 Wiederholungen. Schreiben pro Frage. Zeilen mit dem aktuellen `judge_config_hash` werden übersprungen. Der Hash wird nur zusammen mit Scores geschrieben, die unter dieser Judge-Config entstanden sind.
- [x] Kostenschätzung vor dem Start (nur uncached Calls, Mittelwert der echten Kosten, sonst Token-Heuristik) plus Bestätigung, Fortschritt via Rich, Summary je Variante.
- [x] `runs` speichert `config_hash`, `git_commit` und die gewählten Varianten.

**DoD:** Dry-Run `--n-per-k 1` und der volle Lauf liefen ohne Fehler. Summary und abgerechnete Kosten stehen im PR.

---

### Tag 3 – Visualisierung & Story

#### M7 – Dashboard (Streamlit)
**Branch:** `feat/m7-dashboard`

Sidebar: Run-Auswahl + Filter (Chunking, Embedding, Reranker). Daten via `@st.cache_data` laden.

**Home – Overview & Beweis**
- [x] **Baseline vs. Beste Variante** als `st.metric`-Kacheln mit Delta (Hit@5, Faithfulness, Latenz, Kosten)
- [x] Automatisch generierter Fazit-Satz, z. B. *„Die optimierte Konfiguration steigert Faithfulness von 0,71 auf 0,86 (+21 %) bei +40 ms Latenz.“*
- [x] Sortierbare Ranking-Tabelle, Baseline hervorgehoben

**1 – Methodik** („Warum dieser Ansatz?“)
- [x] **Das Problem:** RAG-Parameter werden oft aus dem Bauch gewählt; schlechte Wahl erzeugt flüssige, aber falsche Antworten – der Fehler bleibt unsichtbar.
- [x] **Warum eigenes Testset:** Öffentliche Benchmarks übertragen sich nicht auf eigene Dokumente.
- [x] **Warum Grid statt Einzeltests:** Parameter beeinflussen sich gegenseitig (kleine Chunks brauchen höheres Top-k).
- [x] **Warum zwei Stufen:** Retrieval-Metriken sind schnell und kostenlos (alle Varianten), Judge ist teuer (nur Top-N).
- [x] **Warum LLM-as-Judge – und seine Grenzen:** skaliert, kann aber verzerrt sein → Validierung gegen manuelle Labels.
- [x] Ablaufdiagramm: Testset → Grid → Retrieval-Filter → Judge → Ergebnis
- [x] Abschnitt „Limitations“

**2 – Heatmap:** Chunking × Embedding, Farbe = wählbare Metrik, Top-k per Slider
**3 – Pareto:** x = Latenz/Kosten, y = Qualität, Pareto-Front + Baseline markiert
**4 – Strategie-Vergleich:** gruppierte Balken – Reranker an/aus, Top-k-Effekt
**5 – Chunk-Viewer:** Dokumentabschnitt wählen → Chunk-Grenzen je Strategie nebeneinander (`st.columns`), farbige `<span>`-Blöcke
**6 – Retrieval-Inspector:** Frage wählen → gefundene Chunks je Variante mit Score, Treffer grün, Judge-Begründung aufklappbar, Filter „schlechteste Antworten“

- [x] Jede Ansicht hat einen `st.expander("Warum diese Ansicht?")` mit 2–3 Sätzen Kontext (Texte aus `app/content/`)

**DoD:** Alle Seiten funktionieren mit echten Daten, keine Hardcodes, Methodik-Seite und Baseline-Vergleich sind sichtbar.

#### M8 – README & Release
**Branch:** `docs/m8-readme`
- [x] Problem → Ansatz → Ergebnisse → Learnings
- [x] Baseline-vs-Best-Ergebnis prominent oben
- [x] 3–4 Screenshots / GIF
- [x] Limitations (synthetisches Testset, Judge-Bias)
- [x] Setup in ≤ 5 Befehlen
- [ ] Deployment auf Streamlit Community Cloud mit Demo-DB, Link in README
- [ ] Release-Tag `v1.0.0`

**DoD:** Jemand Fremdes versteht in 2 Minuten, was das Projekt zeigt und warum der Ansatz besser ist.

---

## 6. Stretch Goals

Sortiert nach Portfolio-Wert. Jeweils eigener Branch `feat/stretch-<name>`.

1. **Judge-Validierung:** 30 Antworten selbst bewerten, Übereinstimmung messen (Cohen's Kappa / Spearman), Ergebnis auf der Methodik-Seite anzeigen
2. **Hybrid Search:** BM25 + Vektor via Reciprocal Rank Fusion
3. **Ragas-Vergleich:** eigene Judge-Scores vs. Ragas
4. **Eval-Regression in CI:** GitHub Action mit Mini-Eval (10 Fragen), schlägt bei Score-Drop fehl
5. **Query Rewriting / HyDE** als zusätzliche Strategie
6. **Docker-Image** + Push auf Docker Hub

---

## 7. Git-Workflow

### Branches
- `main` ist immer lauffähig. Kein direkter Push auf `main`.
- Ein Branch pro Milestone, von aktuellem `main` abzweigen.
- Schema: `<type>/<milestone>-<kurzbeschreibung>` in kebab-case

| Type | Wofür | Beispiel |
|---|---|---|
| `feat/` | neue Funktion | `feat/m3-retrieval-metrics` |
| `fix/` | Bugfix | `fix/hit-overlap-threshold` |
| `refactor/` | Umbau ohne Verhaltensänderung | `refactor/chunking-registry` |
| `docs/` | nur Doku | `docs/m8-readme` |
| `chore/` | Setup, Dependencies, Tooling | `chore/m0-project-setup` |
| `test/` | nur Tests | `test/metrics-edge-cases` |

```bash
git switch main && git pull
git switch -c feat/m3-retrieval-metrics
```

### Commits – Conventional Commits (Englisch)
Format: `<type>(<scope>): <beschreibung im imperativ>`

- Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`
- Scope = Modul oder Milestone: `chunking`, `judge`, `dashboard`, `m3` …
- Imperativ, klein, ohne Punkt, max. ~72 Zeichen
- Ein Commit = eine logische Änderung; lieber mehrere kleine Commits

```
feat(chunking): add recursive chunking with overlap
feat(retrieval): compute hit@k and mrr per variant
fix(retrieval): use char overlap instead of exact match for hits
test(metrics): add edge cases for empty retrieval
refactor(embeddings): move model loading into registry
docs(readme): add baseline vs best results
chore(deps): add sentence-transformers and chromadb
```

Bei Bedarf Body nach einer Leerzeile für das *Warum*:
```
fix(judge): set temperature to 0

Scores varied up to 0.2 between identical runs,
which made variant comparison unreliable.
```

### Pull Requests
- Ein PR pro Milestone, Titel = Conventional-Commit-Format, z. B. `feat(m3): retrieval metrics and baseline`
- Vor dem PR: `ruff check`, `ruff format`, `pytest` lokal grün, DoD erfüllt, Checkboxen in `SPECS.md` abgehakt
- Self-Review im GitHub-Diff (Debug-Prints, auskommentierter Code, Secrets?)
- **Squash-Merge** nach `main`, Branch danach löschen

```bash
git push -u origin feat/m3-retrieval-metrics
gh pr create --fill --base main
# after self-review
gh pr merge --squash --delete-branch
git switch main && git pull
```

### PR-Template (`.github/pull_request_template.md`)
```markdown
## What
<!-- Short summary of the change -->

## Why
<!-- Which milestone / problem does this address? -->

## How
<!-- Key implementation decisions -->

## Results / Screenshots
<!-- Metrics, CLI output or dashboard screenshots if relevant -->

## Checklist
- [ ] DoD of the milestone is met
- [ ] `ruff check` and `ruff format` pass
- [ ] `pytest` passes
- [ ] No secrets, no data files committed
- [ ] SPECS.md checkboxes updated
```

### Releases
- Nach M8: `git tag v1.0.0 && git push --tags`, GitHub Release mit kurzer Zusammenfassung der Findings
- Stretch Goals danach als `v1.1.0`, `v1.2.0` …

---

## 8. Arbeiten mit Cursor

### `.cursor/rules/project.mdc`
```markdown
---
description: Project rules for rag-eval-harness
alwaysApply: true
---
- Code comments and docstrings in English
- Type hints everywhere; Pydantic for all data crossing module boundaries
- Every LLM and embedding call goes through `cache.py`
- No hardcoded model names, paths or thresholds – always read from `experiment.yaml`
- Strategies (chunking, embedding, reranker) are registered in a registry dict, never if/else chains
- Explanatory UI texts live in `app/content/*.md`, not inline in Python
- Follow Conventional Commits for commit message suggestions
- Do not modify files outside the scope of the current milestone
- At the start of each milestone, follow "Git-Automatik" in SPECS.md section 8: verify the previous PR is merged, branch from up-to-date main, never merge PRs yourself
```

### Git-Automatik (Cursor Agent)
Zu Beginn jedes Milestones führt der Agent selbstständig aus:
1. **Prüfen:** Working Tree sauber? Vorheriger Milestone-PR gemergt (`gh pr status` / `git log origin/main`)? Falls nicht → **stoppen und melden**, nicht weiterarbeiten.
2. `git switch main && git pull`
3. Branch mit dem Namen aus Abschnitt 5 anlegen (für Nicht-Milestone-Arbeit Schema aus Abschnitt 7).
4. Während der Umsetzung: kleine, logische Commits im Conventional-Commits-Format.
5. Nach erfüllter DoD: `ruff check`, `ruff format --check`, `pytest` → Checkboxen in `SPECS.md` abhaken → push → `gh pr create` mit Titel im Commit-Format und ausgefülltem PR-Template.
6. **Nicht mergen.** Merge macht Marvin nach dem Self-Review.

### Workflow
- Eine Agent-Session pro Milestone, `@SPECS.md` + Milestone-Nummer referenzieren
- Vor dem Coden: Cursor einen Plan für den Milestone erstellen lassen, prüfen, dann umsetzen
- Nach dem Milestone: Self-Review des PRs → Squash-Merge → nächster Milestone
- M6-Dry-Run: `rag-eval run --n-per-k 1` über alle Fragen, danach der volle Lauf
- Erst mit 10 Fragen testen, dann hochskalieren

---

## 9. Risiken

| Risiko | Gegenmaßnahme |
|---|---|
| LLM-Kosten explodieren | Cache, Top-N-Filter, Kostenschätzung vor dem Lauf |
| Testset zu einfach (alle ≈ 100 %) | Multi-Hop- und unanswerable-Fragen, längere Dokumente |
| Baseline ist schon sehr gut → kein „Beweis“ | Ehrlich dokumentieren; Ergebnis „Defaults reichen hier“ ist auch eine valide Erkenntnis |
| `bge-m3` zu langsam auf dem Mac | durch `bge-small` ersetzen oder Embeddings einmalig vorab bauen |
| Hit-Definition ungenau | Schwelle in Config, im README und auf Methodik-Seite dokumentieren |
| Judge inkonsistent | Temperatur 0, Pydantic-Output, Stretch Goal 1 |
| Milestone-Branch zweigt von veraltetem `main` ab | Git-Automatik Schritt 1 prüft gemergten PR vor dem Branchen |
| Temperatur wird nicht an die API gesendet (vom Modell abgelehnt), Ausgaben sind nicht deterministisch | Reproduzierbarkeit kommt aus dem Cache: identische Prompts liefern die gespeicherte Antwort |
