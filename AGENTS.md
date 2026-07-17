# AGENTS.md

Guidelines for agentic coding agents working in this repository.

---

## Project Overview

A Python toolkit for running large-scale batch inference jobs against the Google Gemini API (via Vertex AI). The workflow is:

1. **Generate** – `WorkflowManager.generate()` reads a CSV and produces JSONL request files (up to 100,000 requests each).
2. **Submit** – `Gemini/submit_batch_job.py` uploads JSONL to GCS and submits `batchPredictionJobs`.
3. **Monitor** – `Gemini/monitor_batch_jobs.py` polls job status with a live Rich terminal UI.
4. **Download** – `Gemini/download_results.py` incrementally fetches result JSONL files from GCS.
5. **Parse** – `WorkflowManager.parse_results()` reads downloaded results, calls the task's `parse_response()`, and returns a pandas DataFrame.

The Jupyter notebook `Batch_Launcher.ipynb` is the primary user-facing entry point.

---

## Directory Structure

```
gemini_batch_api/
├── Batch_Launcher.ipynb          # Main notebook entry point
├── AGENTS.md                     # This file
└── Gemini/
    ├── submit_batch_job.py       # CLI: upload JSONL + submit batch jobs
    ├── monitor_batch_jobs.py     # CLI: monitor running jobs (Rich UI)
    ├── download_results.py       # CLI: download results from GCS
    ├── core/
    │   ├── __init__.py
    │   ├── workflow.py           # WorkflowManager (generate + parse)
    │   └── pricing.py            # Token pricing config + cost helpers
    └── tasks/
        ├── base_task.py          # Abstract base class for all tasks
        ├── postprocess.py        # Bbox post-processing helpers (shared by detection tasks)
        ├── image_category.py     # Concrete task: 12-category image classification
        └── watermark_detect.py  # Concrete task: watermark detection with bbox output
```

---

## Runtime Requirements

There is no `requirements.txt` or `pyproject.toml`. Install dependencies manually:

```bash
pip install google-genai google-cloud-storage pandas rich
```

Python **3.10+** required (3.12 recommended based on cached bytecode). The project uses standard `typing` generics (`List`, `Dict`, `Optional`, `Any`) rather than the built-in generic syntax (`list[...]`), so 3.9 would also work technically, but 3.10+ is the tested baseline.

---

## Build / Lint / Test Commands

**There is no build system, no test suite, and no linter configured in this project.**

There are no `Makefile`, `tox.ini`, `pytest.ini`, `pyproject.toml`, or CI/CD workflows. All scripts are run directly with Python.

### Running the scripts

```bash
# Submit batch jobs
python Gemini/submit_batch_job.py --help

# Monitor jobs
python Gemini/monitor_batch_jobs.py --help

# Download results
python Gemini/download_results.py --help
```

### If you add tests

Use `pytest`. Place test files under a `tests/` directory with the naming pattern `test_<module>.py`. Run a single test with:

```bash
pytest tests/test_workflow.py::test_generate_splits_large_input -v
```

### If you add linting

`ruff` and `mypy` are recommended:

```bash
ruff check Gemini/
mypy Gemini/ --ignore-missing-imports
```

---

## Code Style Guidelines

### Language of Comments and Strings

- **User-facing output** (print statements, Rich UI labels, docstrings, inline comments) is written in **Chinese**. Continue this convention for any output visible to the end user.
- **Code identifiers** (variable names, function names, class names) are in **English**.
- Jupyter notebook cells and markdown are in Chinese.

### Imports

- Order: standard library → third-party → local. Each group separated by a blank line.
- Within `Gemini/` package, use **relative imports** for intra-package references:
  ```python
  from .pricing import calculate_cost, format_cost     # within core/
  from ..tasks.base_task import BaseTask                # crossing subpackages
  ```
- Use **absolute imports** in top-level scripts and the notebook:
  ```python
  from Gemini.core.workflow import WorkflowManager
  ```
- Import only what is needed; avoid wildcard imports (`from module import *`).

### Type Annotations

- Annotate all public function signatures with parameter types and return types.
- Use `typing` module generics (`List`, `Dict`, `Optional`, `Any`, `Iterator`, `Tuple`) — **not** the built-in PEP 585 forms (`list[...]`, `dict[...]`) since the code targets Python 3.10 with the older style already established.
- Use `Optional[X]` for values that can be `None`; return `None` explicitly rather than raising when a value is legitimately absent.

```python
# Correct style
def get_model_pricing(model_version: str) -> Optional[Dict[str, float]]:
    ...

def calculate_cost(input_tokens: int, output_tokens: int, model_version: str) -> Optional[float]:
    ...
```

### Naming Conventions

| Kind | Convention | Example |
|---|---|---|
| Classes | `PascalCase` | `WorkflowManager`, `ImageCategoryTask` |
| Functions / methods | `snake_case` | `generate_safe_batch_dir_name` |
| Private methods | `_snake_case` (single leading underscore) | `_parse_gcs_path`, `_extract_metadata` |
| Constants / config dicts | `UPPER_SNAKE_CASE` | `MODEL_PRICING`, `TASK_NAME`, `RUN_ID` |
| Local variables / params | `snake_case` | `input_df`, `batch_size`, `job_name` |

### Docstrings

- Every public class and method must have a docstring.
- Use **Google-style** docstrings with `Args:` and `Returns:` sections:

```python
def calculate_cost(input_tokens: int, output_tokens: int, model_version: str) -> Optional[float]:
    """计算API调用成本。

    Args:
        input_tokens: 输入token数量
        output_tokens: 输出token数量
        model_version: 模型版本字符串

    Returns:
        成本（美元），若模型不在定价表中则返回None
    """
```

- Module-level docstrings are encouraged for `core/` modules.

### Error Handling

- Use `try/except Exception as e` for broad network/API error catches; log with `print(f"错误: {e}")`.
- Implement **exponential backoff with jitter** for retryable network errors (see `submit_batch_job.py` for the pattern).
- Raise `ValueError` for invalid inputs (invalid task names, out-of-range classification values, etc.).
- Silently skip malformed JSONL lines with `json.JSONDecodeError: pass` and a `continue` — do not crash batch parsing on one bad line.
- Use guard clauses (`if not x: continue`) to skip missing fields rather than nested `if` trees.
- Return `None` or an empty `pd.DataFrame()` as graceful fallbacks where appropriate.

### Task Plugin Pattern

New task types are added as subclasses of `BaseTask` in `Gemini/tasks/`. The class name must derive from the task name by title-casing the snake_case filename (e.g., `image_category` → `ImageCategoryTask`). Each task must implement:

- `get_system_instruction() -> str`
- `get_generation_config() -> dict`
- `prepare_inputs(df: pd.DataFrame) -> Iterator[Dict[str, Any]]`
- `make_request_parts(input_item: Any, gcs_prefix: str) -> List[Dict[str, Any]]`
- `parse_response(response_text: str, original_input: Any) -> List[Dict[str, Any]]`

Optional override:

- `input_filter(df: pd.DataFrame) -> pd.DataFrame`

Tasks are loaded dynamically via `importlib.import_module` — do not import them statically in `workflow.py`.

### Formatting

- **Indentation:** 4 spaces (no tabs).
- **Line length:** no enforced limit, but prefer staying under 120 characters for readability.
- **Strings:** prefer double quotes for string literals (`"..."`) — consistent with existing code.
- **Blank lines:** two blank lines between top-level definitions; one blank line between methods.
- No trailing whitespace.

### GCS / Vertex AI Conventions

- GCS paths are always parsed and constructed via `_parse_gcs_path` helpers — never manipulated with raw string splitting outside of that utility.
- Batch job names and GCS directory names are sanitized with `generate_safe_batch_dir_name` before use.
- Always use `vertexai=True` when initializing `genai.Client` and pass `http_options=HttpOptions(api_version="v1")`.
- Safety filters are disabled for batch jobs in this project (`safety_settings` set to `BLOCK_NONE` for all harm categories).

---

## Known Issues

- Stale `__pycache__` entries exist for `batch_client.py`, `monitor.py`, and `storage.py` (removed in an earlier refactor) — they are harmless but can be deleted.
- There is no `Gemini/__init__.py`, so `Gemini` must be on `sys.path` (the notebook does this implicitly when run from the repo root).
