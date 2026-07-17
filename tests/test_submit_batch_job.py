import os
from pathlib import Path
from typing import Tuple
from unittest.mock import MagicMock, patch

from Gemini.submit_batch_job import upload_to_gcs


def _build_storage_mocks() -> Tuple[MagicMock, MagicMock]:
    storage_client = MagicMock()
    bucket = storage_client.bucket.return_value
    blob = bucket.blob.return_value
    return storage_client, blob


def test_upload_uses_extended_timeout_retry_and_resumable_chunk(tmp_path: Path) -> None:
    source_file = tmp_path / "batch.jsonl"
    source_file.write_bytes(b"test-data")
    storage_client, blob = _build_storage_mocks()
    blob.exists.return_value = False

    with patch("Gemini.submit_batch_job.storage.Client", return_value=storage_client):
        result = upload_to_gcs(
            "test-bucket",
            str(source_file),
            "staging/batch.jsonl",
            request_timeout=600.0,
            retry_deadline=3600.0,
            chunk_size_mb=8,
        )

    assert result == "gs://test-bucket/staging/batch.jsonl"
    assert blob.chunk_size == 8 * 1024 * 1024
    upload_kwargs = blob.upload_from_filename.call_args.kwargs
    assert upload_kwargs["timeout"] == 600.0
    assert upload_kwargs["retry"]._timeout == 3600.0


def test_upload_skips_existing_object_with_same_size(tmp_path: Path) -> None:
    source_file = tmp_path / "batch.jsonl"
    source_file.write_bytes(b"already-uploaded")
    storage_client, blob = _build_storage_mocks()
    blob.exists.return_value = True
    blob.size = os.path.getsize(source_file)

    with patch("Gemini.submit_batch_job.storage.Client", return_value=storage_client):
        result = upload_to_gcs("test-bucket", str(source_file), "staging/batch.jsonl")

    assert result == "gs://test-bucket/staging/batch.jsonl"
    blob.reload.assert_called_once()
    blob.upload_from_filename.assert_not_called()


def test_upload_replaces_existing_object_with_different_size(tmp_path: Path) -> None:
    source_file = tmp_path / "batch.jsonl"
    source_file.write_bytes(b"new-complete-content")
    storage_client, blob = _build_storage_mocks()
    blob.exists.return_value = True
    blob.size = 1

    with patch("Gemini.submit_batch_job.storage.Client", return_value=storage_client):
        result = upload_to_gcs("test-bucket", str(source_file), "staging/batch.jsonl")

    assert result == "gs://test-bucket/staging/batch.jsonl"
    blob.upload_from_filename.assert_called_once()
