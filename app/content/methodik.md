## Das Problem

RAG-Parameter werden oft aus einem Tutorial übernommen. Chunk-Größe, Embedding, Top-k und Reranker verändern, welche Stellen im Kontext landen. Eine flüssige Antwort kann trotzdem falsch sein, und ohne einen festen Fragenkatalog bleibt der Fehler unsichtbar.

## Warum ein eigenes Testset

Öffentliche Benchmarks messen andere Dokumente und andere Fragen. Sie sagen nicht, ob eine Pipeline auf diesem Korpus die Stellen findet, die eine Antwort tragen. Die Fragen sind aus den eigenen Texten erzeugt und danach geprüft. Jede beantwortbare Frage hat Evidence-Spans im bereinigten Dokument; unbeantwortbare Fragen haben keine.

## Warum ein Grid statt einzelner Tests

Chunking, Embedding, Top-k und Reranker wirken aufeinander. Kleine Chunks und ein kleines Top-k können dieselbe Information verfehlen, die ein größeres Fenster noch enthält. Ein Faktor nach dem anderen verdeckt diese Wechselwirkung. Das Grid ist das volle Produkt aus der Konfiguration, hier 54 Varianten. Die Baseline ist der Tutorial-Default und läuft in jedem Vergleich mit.

## Warum zwei Stufen

Retrieval-Metriken brauchen kein Sprachmodell. Hit@k und MRR lassen unbeantwortbare Fragen aus, Evidence Recall gilt für Multi-Hop-Fragen, und die Schwelle dafür steht als `hit_overlap_threshold` in `experiment.yaml`. Diese Werte gibt es für alle 54 Varianten. Generierung und Judge laufen nur für die Shortlist: die besten Varianten je Top-k, dazu die Baseline und der Embedding-Tausch. Der Judge ist der teure Schritt. Produktionskosten sind danach nur die Generierung pro Frage. Evaluationskosten sind der Judge und werden getrennt ausgewiesen.

## Warum ein LLM als Judge, und wo er aufhört

Vier Scores von Hand über jede Antwort zu legen skaliert nicht. Ein zweites Modell vergibt Faithfulness, Answer Relevance, Context Recall und Answer Correctness auf der Skala 0, 0,5 oder 1 und schreibt die Begründung vor die Zahl. Ablehnungen, die der Regel widersprechen, korrigiert der Code. Der Judge kann trotzdem danebenliegen oder zwischen Wiederholungen springen. Deshalb ist eine Konsistenzmessung Teil der Grenzen unten, und keine Kachel behauptet eine Genauigkeit, die das Intervall nicht hergibt.

## Ablauf

<div style="display:flex;flex-wrap:wrap;gap:0.4rem;align-items:center;margin:1rem 0;">
  <span style="border:1px solid #64748b;border-radius:8px;padding:0.45rem 0.7rem;">Testset</span>
  <span>→</span>
  <span style="border:1px solid #64748b;border-radius:8px;padding:0.45rem 0.7rem;">Varianten-Grid</span>
  <span>→</span>
  <span style="border:1px solid #64748b;border-radius:8px;padding:0.45rem 0.7rem;">Retrieval für alle</span>
  <span>→</span>
  <span style="border:1px solid #64748b;border-radius:8px;padding:0.45rem 0.7rem;">Judge für die Shortlist</span>
  <span>→</span>
  <span style="border:1px solid #64748b;border-radius:8px;padding:0.45rem 0.7rem;">Vergleich</span>
</div>

## Limitations

Das Testset ist synthetisch. Ein Modell hat Fragen und Antworten aus den Quellpassagen entworfen, danach wurden sie geprüft. Es sind keine echten Nutzerfragen.

Mehrere der besten Varianten liegen bei einer Correctness von 0,99 bis 1,00. Das Grid trennt diese Spitze nicht mehr. Der sichtbare Abstand ist der zwischen der Baseline und dem Rest.

Es sind 50 Fragen. Die 95-%-Intervalle sind ein Bootstrap mit 1.000 Ziehungen über diese Fragen und einem festen Seed. Überlappen sich zwei Intervalle, sind die Varianten bei n=50 nicht unterscheidbar. Beim paarweisen Vergleich heißt dasselbe: das Intervall der Differenz enthält 0.

`llm.temperature` steht in der Konfiguration auf 0. Die Messages API nimmt das Feld nicht an, der Client sendet es nicht. Dieselbe Prompt bleibt nur stabil, weil die Antwort aus dem Cache kommt.

Die Konsistenz des Judges wurde nach der geschärften Rubrik gemessen, 10 Baseline-Antworten mal 3 Wiederholungen, jeweils mit eigenem Cache-Key. Die maximale Score-Spanne war 0 für Faithfulness, Answer Relevance und Context Recall. Answer Correctness hatte eine maximale Spanne von 0,5, nur bei q002, mit den Rohwerten 0, 0 und 0,5.
