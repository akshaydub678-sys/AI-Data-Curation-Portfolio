# AI Dataset Annotation, QA & Evaluation Framework

Evaluates a labeled CSV for empty text, invalid labels, label distribution,
and disagreement between annotators on the same item.

## Run
```bash
python evaluate.py
```
The supplied annotations are synthetic examples. The report flags disagreements
for human review; it does not automatically decide the correct label or claim
a formal Cohen's kappa/Fleiss' kappa score.
