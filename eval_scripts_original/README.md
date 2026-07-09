# eval_scripts_original/ — client-provided metric scripts (excluded)

The original rule-based metric scripts that lived in this directory — correctness/structure
validation, repetitiveness scoring, and sentence-length checks — were provided by the client
and are excluded from this portfolio copy as client IP.

## How the evaluation runner loads them

`src/evaluation/evaluator.py` adds this directory to `sys.path` at runtime and imports five
modules by name:

- `is_correct_structure`
- `is_correct_structure_wo_count`
- `sentences_length_correct`
- `sentences_length_share`
- `repetitiveness`

Each module must expose a callable with this signature:

```python
def perform_eval(run_data: dict, example) -> dict:
    """
    run_data = {
        "inputs":  lesson_data,                       # the dataset row (cefr_level, topic, n_sentences, max_words, ...)
        "outputs": {"sentences": ["...", "..."]}      # the model's generated sentences
    }
    example is passed as None by the runner.
    Returns a dict of metric outputs (e.g. {"score": ..., ...}); exceptions are
    caught by the runner and stored as {"error": "..."}.
    """
```

To make the pipeline fully runnable, drop in your own implementations of the five modules
above (any `dict` return shape works — results are stored verbatim in the per-lesson JSON
under `evaluations.<metric_name>`), or trim the registry in
`src/evaluation/evaluator.py::load_evaluation_scripts()` to the scripts you provide.
