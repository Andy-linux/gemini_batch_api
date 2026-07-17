import csv
import hashlib
import json
from pathlib import Path

import pytest

from Gemini.prepare_mapped_input import prepare_mapped_input

ROUTES = {
    "data.example-media.test": "gs://demo-batch-bucket/media",
    "gallery-model.example-media.test": "gs://demo-batch-bucket/gallery-model",
}

def _write_source(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["post_id", "image_name", "image_index", "r2_url"],
        )
        writer.writeheader()
        writer.writerows(rows)

def _write_routes(path: Path) -> None:
    path.write_text(json.dumps(ROUTES), encoding="utf-8")

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def test_prepare_input_renames_url_and_builds_stable_custom_id(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    output = tmp_path / "mapped.csv"
    mapping = tmp_path / "mapping.json"
    manifest = tmp_path / "manifest.json"
    _write_routes(mapping)
    _write_source(
        source,
        [
            {
                "post_id": "100",
                "image_name": "0.webp",
                "image_index": "0",
                "r2_url": "https://data.example-media.test/100/0.webp",
            },
            {
                "post_id": "200",
                "image_name": "1.webp",
                "image_index": "1",
                "r2_url": "https://gallery-model.example-media.test/200/1.webp",
            },
        ],
    )

    prepare_mapped_input(source, output, mapping, manifest)

    with output.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == [
        "custom_id",
        "post_id",
        "image_name",
        "image_index",
        "url",
    ]
    assert rows[0]["custom_id"] == "100_0"
    assert rows[0]["url"] == "https://data.example-media.test/100/0.webp"
    assert rows[1]["custom_id"] == "200_1"

def test_prepare_input_rejects_unknown_domain_atomically(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    output = tmp_path / "mapped.csv"
    mapping = tmp_path / "mapping.json"
    manifest = tmp_path / "manifest.json"
    _write_routes(mapping)
    _write_source(
        source,
        [
            {
                "post_id": "999",
                "image_name": "0.webp",
                "image_index": "0",
                "r2_url": "https://unknown.example/999/0.webp",
            }
        ],
    )

    with pytest.raises(ValueError, match="未配置域名映射"):
        prepare_mapped_input(source, output, mapping, manifest)

    assert not output.exists()
    assert not manifest.exists()
    assert not output.with_suffix(".csv.tmp").exists()

def test_prepare_input_manifest_contains_counts_routes_and_hashes(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    output = tmp_path / "mapped.csv"
    mapping = tmp_path / "mapping.json"
    manifest = tmp_path / "manifest.json"
    _write_routes(mapping)
    _write_source(
        source,
        [
            {
                "post_id": "100",
                "image_name": "0.webp",
                "image_index": "0",
                "r2_url": "https://data.example-media.test/100/0.webp",
            },
            {
                "post_id": "101",
                "image_name": "0.webp",
                "image_index": "0",
                "r2_url": "https://data.example-media.test/101/0.webp",
            },
        ],
    )

    result = prepare_mapped_input(source, output, mapping, manifest)
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))

    assert result["row_count"] == 2
    assert manifest_data["domain_counts"] == {
        "data.example-media.test": 2,
    }
    assert manifest_data["image_bucket_map"] == ROUTES
    assert manifest_data["source_sha256"] == _sha256(source)
    assert manifest_data["output_sha256"] == _sha256(output)

def test_prepare_input_does_not_overwrite_existing_output(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    output = tmp_path / "mapped.csv"
    mapping = tmp_path / "mapping.json"
    manifest = tmp_path / "manifest.json"
    _write_routes(mapping)
    _write_source(
        source,
        [
            {
                "post_id": "100",
                "image_name": "0.webp",
                "image_index": "0",
                "r2_url": "https://data.example-media.test/100/0.webp",
            }
        ],
    )
    output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="目标文件已存在"):
        prepare_mapped_input(source, output, mapping, manifest)

    assert output.read_text(encoding="utf-8") == "existing"

