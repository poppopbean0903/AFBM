# Curated Investigation Results

This directory is a derived, paper-oriented index over `results/`.
Raw experiment outputs remain in their original locations.

## Files

- `manifest.csv`: one row per result artifact with model/task/type metadata.
- `status_matrix.csv` and `status_matrix.md`: model-by-task completion view.
- `tables/`: normalized paper-source tables and artifact summaries.
- `gallery.md`: existing figure candidates grouped by model and task.
- `paper_figures/`: regenerated paper-style figures when `make_paper_figures.py` is run.

## Regeneration

```bash
python Investigation/scripts/curate_results.py --results-root Investigation/results
python Investigation/scripts/make_paper_figures.py --results-root Investigation/results --formats png
```

## Status Matrix

| model             | calibration   | exp1     | sweep    | task1    | task2    | task3    | task4    | task5    | task6    | task6b   | subspace_overlap   | cross_model   |
|:------------------|:--------------|:---------|:---------|:---------|:---------|:---------|:---------|:---------|:---------|:---------|:-------------------|:--------------|
| DeepSeek-MoE-16B  | partial       | complete | complete | complete | complete | complete | complete | complete | complete | complete | complete           | missing       |
| DeepSeek-V2-Lite  | partial       | missing  | complete | complete | complete | complete | complete | complete | complete | complete | complete           | missing       |
| Moonlight-16B-A3B | partial       | complete | complete | complete | complete | complete | complete | complete | complete | complete | complete           | missing       |
| cross_model       | missing       | missing  | missing  | missing  | missing  | missing  | missing  | missing  | missing  | missing  | missing            | complete      |
| global            | partial       | missing  | complete | missing  | missing  | missing  | missing  | missing  | partial  | missing  | missing            | missing       |
