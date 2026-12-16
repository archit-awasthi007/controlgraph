Embedder `fastembed`, reranker `fastembed`, LLM `azure`, top_k=6

| mode | evidence_recall | complete | mrr | family_precision | context_recall | context_precision | faithfulness | latency s |
|---|---|---|---|---|---|---|---|---|
| vector | 0.806 | 0.722 | 0.747 | 1 | 0.87 | 0.681 | 0.931 | 3.426 |
| bm25 | 0.972 | 0.944 | 0.972 | 1 | 0.944 | 0.961 | 0.898 | 3.156 |
| graph | 0.972 | 0.944 | 0.963 | 1 | 0.907 | 0.887 | 0.89 | 4.006 |
| hybrid | 1.0 | 1.0 | 0.963 | 1 | 1.0 | 0.829 | 0.913 | 6.592 |

complete@k by question type:

| mode | aggregation | disambiguation | lookup | multi_hop | symptom |
|---|---|---|---|---|---|
| vector | 0.5 | 1.0 | 0.75 | 0.714 | 0.75 |
| bm25 | 1.0 | 1.0 | 1.0 | 0.857 | 1.0 |
| graph | 1.0 | 1.0 | 1.0 | 1.0 | 0.75 |
| hybrid | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
