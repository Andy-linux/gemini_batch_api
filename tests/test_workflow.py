import json
from pathlib import Path

import pandas as pd
import pytest

from Gemini.core.workflow import WorkflowManager

IMAGE_BUCKET_MAP = {
    "data.example-media.test": "demo-batch-bucket/media",
    "channel-data.example-media.test": "gs://demo-batch-bucket/media-channel-data",
    "mediapicks-fvck.example-media.test": "demo-batch-bucket/fvck",
}

def _read_requests(paths: list[str]) -> list[dict]:
    requests = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as file:
            requests.extend(json.loads(line) for line in file if line.strip())
    return requests

def _file_uri(request: dict) -> str:
    return request["request"]["contents"][0]["parts"][1]["fileData"]["fileUri"]

def test_generate_routes_each_http_host_to_its_gcs_prefix(tmp_path: Path) -> None:
    manager = WorkflowManager(
        task_name="watermark_detect",
        image_bucket_map=IMAGE_BUCKET_MAP,
        base_dir=str(tmp_path),
        run_id="route-test",
    )
    input_df = pd.DataFrame(
        [
            {
                "custom_id": "100_0",
                "image_name": "0.webp",
                "url": "https://data.example-media.test/100/0.webp",
            },
            {
                "custom_id": "200_1",
                "image_name": "1.webp",
                "url": "https://mediapicks-fvck.example-media.test/200/1.webp",
            },
        ]
    )

    requests = _read_requests(manager.generate(input_df, batch_size=10))

    assert [_file_uri(request) for request in requests] == [
        "gs://demo-batch-bucket/media/100/0.webp",
        "gs://demo-batch-bucket/fvck/200/1.webp",
    ]

def test_generate_rejects_unmapped_http_host_and_removes_partial_files(tmp_path: Path) -> None:
    manager = WorkflowManager(
        task_name="watermark_detect",
        image_bucket_map=IMAGE_BUCKET_MAP,
        base_dir=str(tmp_path),
        run_id="unknown-route",
    )
    input_df = pd.DataFrame(
        [
            {
                "custom_id": "100_0",
                "image_name": "0.webp",
                "url": "https://data.example-media.test/100/0.webp",
            },
            {
                "custom_id": "999_0",
                "image_name": "0.webp",
                "url": "https://unknown.example/999/0.webp",
            },
        ]
    )

    with pytest.raises(ValueError, match="未配置图片域名映射"):
        manager.generate(input_df, batch_size=1)

    assert list(Path(manager.jsonl_dir).glob("*.jsonl")) == []

def test_generate_accepts_complete_gcs_uri_per_row(tmp_path: Path) -> None:
    manager = WorkflowManager(
        task_name="watermark_detect",
        base_dir=str(tmp_path),
        run_id="gcs-uri",
    )
    input_df = pd.DataFrame(
        [
            {
                "custom_id": "100_0",
                "image_name": "0.webp",
                "url": "gs://another-bucket/custom-prefix/100/0.webp",
            }
        ]
    )

    requests = _read_requests(manager.generate(input_df))

    assert _file_uri(requests[0]) == "gs://another-bucket/custom-prefix/100/0.webp"

def test_generate_streams_requests_into_numbered_files(tmp_path: Path) -> None:
    manager = WorkflowManager(
        task_name="watermark_detect",
        image_bucket="demo-batch-bucket/media",
        base_dir=str(tmp_path),
        run_id="stream",
    )
    input_df = pd.DataFrame(
        [
            {
                "custom_id": f"{index}_0",
                "image_name": "0.webp",
                "url": f"https://data.example-media.test/{index}/0.webp",
            }
            for index in range(5)
        ]
    )

    paths = manager.generate(input_df, batch_size=2)

    assert [Path(path).name for path in paths] == [
        "WatermarkDetectTask_batch_001.jsonl",
        "WatermarkDetectTask_batch_002.jsonl",
        "WatermarkDetectTask_batch_003.jsonl",
    ]
    assert [len(_read_requests([path])) for path in paths] == [2, 2, 1]

def test_generate_from_csv_preserves_batch_numbering_across_chunks(tmp_path: Path) -> None:
    input_csv = tmp_path / "input.csv"
    pd.DataFrame(
        [
            {
                "custom_id": f"{index}_0",
                "image_name": "0.webp",
                "url": f"https://data.example-media.test/{index}/0.webp",
            }
            for index in range(5)
        ]
    ).to_csv(input_csv, index=False)
    manager = WorkflowManager(
        task_name="watermark_detect",
        image_bucket_map=IMAGE_BUCKET_MAP,
        base_dir=str(tmp_path),
        run_id="csv-stream",
    )

    paths = manager.generate_from_csv(
        str(input_csv),
        batch_size=3,
        chunksize=2,
    )

    assert [len(_read_requests([path])) for path in paths] == [3, 2]
    assert [request["custom_id"] for request in _read_requests(paths)] == [
        "0_0",
        "1_0",
        "2_0",
        "3_0",
        "4_0",
    ]

