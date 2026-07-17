import json
from pathlib import Path

def test_notebook_uses_multi_bucket_mapping_and_chunked_generation() -> None:
    notebook_path = Path(__file__).parents[1] / "Batch_Launcher.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )

    expected_fragments = [
        'RUN_ID = "gallery_first2_r2_20260716"',
        'CONTROL_BUCKET = "demo-batch-bucket"',
        '"data.example-media.test": "gs://demo-batch-bucket/media"',
        '"channel-data.example-media.test": "gs://demo-batch-bucket/media-channel-data"',
        '"mediapicks-fvck.example-media.test": "gs://demo-batch-bucket/fvck"',
        '"gallery-bondage-bukkake-lesbian-shemale.example-media.test": "gs://demo-batch-bucket/gallery-bbls"',
        '"gallery-model.example-media.test": "gs://demo-batch-bucket/gallery-model"',
        '"gallery_first2_r2_delivery_snapshot_20260716_mapped.csv"',
        "manager.generate_from_csv(",
        "batch_size=BATCH_SIZE",
        "chunksize=CSV_CHUNK_SIZE",
        "!python -u Gemini/submit_batch_job.py",
        "--upload_timeout 600",
        "--upload_retry_deadline 3600",
        "--upload_chunk_size_mb 8",
    ]

    for fragment in expected_fragments:
        assert fragment in source
