import importlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def _load_module():
    spec = importlib.util.find_spec("Gemini.prepare_gallery_cut_inputs")
    assert spec is not None, "Gemini.prepare_gallery_cut_inputs 尚未实现"
    return importlib.import_module("Gemini.prepare_gallery_cut_inputs")

def _request():
    return {
        "contents": [{"role": "user", "parts": [{"text": "检测水印"}]}],
        "generationConfig": {"temperature": 0},
    }

def test_valid_candidate_becomes_strict_detection_csv_row() -> None:
    module = _load_module()
    item = {
        "custom_id": "123_0",
        "request": _request(),
        "response": {
            "candidates": [
                {"content": {"parts": [{"text": "[[900, 100, 990, 300]]"}]}}
            ]
        },
    }

    result = module.classify_result_item(item)

    assert result["kind"] == "success"
    assert result["recovery_request"] is None
    assert result["detection"]["custom_id"] == "123_0"
    assert result["detection"]["has_watermark"] == "true"
    bboxes = json.loads(result["detection"]["bboxes"])
    assert bboxes
    assert all(0.0 <= value <= 1.0 for bbox in bboxes for value in bbox)

def test_prompt_feedback_is_kept_for_recovery() -> None:
    module = _load_module()
    item = {
        "custom_id": "123_1",
        "request": _request(),
        "response": {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
    }

    result = module.classify_result_item(item)

    assert result["kind"] == "prompt_feedback"
    assert result["detection"] is None
    assert result["recovery_request"] == {
        "custom_id": "123_1",
        "request": item["request"],
    }

def test_api_failure_and_parse_failure_are_kept_for_recovery() -> None:
    module = _load_module()
    api_failed = {
        "custom_id": "200_0",
        "request": _request(),
        "status": '{"code":13,"message":"failed"}',
        "response": {},
    }
    parse_failed = {
        "custom_id": "200_1",
        "request": _request(),
        "response": {
            "candidates": [
                {"content": {"parts": [{"text": "无法识别的自由文本"}]}}
            ]
        },
    }

    api_result = module.classify_result_item(api_failed)
    parse_result = module.classify_result_item(parse_failed)

    assert api_result["kind"] == "api_failed"
    assert parse_result["kind"] == "parse_failed"
    assert api_result["recovery_request"]["custom_id"] == "200_0"
    assert parse_result["recovery_request"]["custom_id"] == "200_1"

def test_duplicate_sample_url_can_copy_detection_to_missing_identity() -> None:
    module = _load_module()
    detections = {
        "300_0": {
            "custom_id": "300_0",
            "has_watermark": "false",
            "bboxes": "[]",
        }
    }
    sample_urls = {
        "300_0": "https://data.example-media.test/300/0.webp",
        "300_1": "https://data.example-media.test/300/0.webp",
    }

    completed, copied = module.complete_duplicate_sample_detections(
        detections, sample_urls
    )

    assert copied == {"300_1": "300_0"}
    assert completed["300_1"] == {
        "custom_id": "300_1",
        "has_watermark": "false",
        "bboxes": "[]",
    }

def test_post_split_priority_is_first_then_media_then_remaining() -> None:
    module = _load_module()
    first = {"1", "2"}
    media = {"2", "3"}

    assert module.resolve_post_split("1", first, media) == 1
    assert module.resolve_post_split("2", first, media) == 1
    assert module.resolve_post_split("3", first, media) == 2
    assert module.resolve_post_split("4", first, media) == 3

def test_current_deployment_requires_exact_default_route_and_contiguous_indices() -> None:
    module = _load_module()

    assert module.is_current_deployment_route(
        "123", 2, "https://data.example-media.test/123/2.webp"
    )
    assert not module.is_current_deployment_route(
        "123", 2, "https://channel-data.example-media.test/123/2.webp"
    )
    assert not module.is_current_deployment_route(
        "123", 2, "https://data.example-media.test/cut/123/2.webp"
    )
    assert module.has_contiguous_zero_based_indices([0, 1, 2])
    assert not module.has_contiguous_zero_based_indices([0, 2])
    assert not module.has_contiguous_zero_based_indices([1, 2])

def test_collect_jsonl_post_ids_uses_authoritative_jsonl_and_filter(tmp_path) -> None:
    module = _load_module()
    path = tmp_path / "media.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"post_id": "1", "payload": "a"}),
                json.dumps({"post_id": "2", "payload": "b"}),
                json.dumps({"post_id": "2", "payload": "c"}),
                json.dumps({"post_id": "9", "payload": "d"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stats = module.collect_jsonl_post_ids(path, allowed_ids={"1", "2", "3"})

    assert stats["row_count"] == 4
    assert stats["missing_post_id_rows"] == 0
    assert stats["post_ids"] == {"1", "2"}

def test_stream_parse_results_writes_success_parquet_and_recovery_jsonl(
    tmp_path,
) -> None:
    module = _load_module()
    input_path = tmp_path / "merged.jsonl"
    success_item = {
        "custom_id": "10_0",
        "request": _request(),
        "response": {
            "candidates": [{"content": {"parts": [{"text": "[]"}]}}]
        },
    }
    prompt_item = {
        "custom_id": "10_1",
        "request": _request(),
        "response": {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
    }
    api_item = {
        "custom_id": "11_0",
        "request": _request(),
        "status": "failed",
        "response": {},
    }
    parse_item = {
        "custom_id": "11_1",
        "request": _request(),
        "response": {
            "candidates": [{"content": {"parts": [{"text": "bad"}]}}]
        },
    }
    input_path.write_text(
        "\n".join(json.dumps(item) for item in [success_item, prompt_item, api_item, parse_item])
        + "\n",
        encoding="utf-8",
    )
    parsed_path = tmp_path / "parsed.parquet"
    recovery_dir = tmp_path / "recovery"
    errors_path = tmp_path / "errors.jsonl"

    stats = module.stream_parse_results(
        input_path=input_path,
        parsed_path=parsed_path,
        recovery_dir=recovery_dir,
        errors_path=errors_path,
        batch_size=2,
    )

    assert stats == {
        "result_rows": 4,
        "parsed_success_rows": 1,
        "prompt_feedback_rows": 1,
        "api_failed_rows": 1,
        "parse_failed_rows": 1,
        "recovery_rows": 3,
        "recovery_files": 2,
    }
    parsed = pq.read_table(parsed_path).to_pylist()
    assert parsed == [
        {
            "custom_id": "10_0",
            "post_id": "10",
            "image_index": 0,
            "has_watermark": False,
            "bboxes": "[]",
        }
    ]
    recovery_lines = []
    for path in sorted(recovery_dir.glob("*.jsonl")):
        recovery_lines.extend(
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        )
    assert [item["custom_id"] for item in recovery_lines] == ["10_1", "11_0", "11_1"]
    error_kinds = [
        json.loads(line)["kind"]
        for line in errors_path.read_text(encoding="utf-8").splitlines()
    ]
    assert error_kinds == ["prompt_feedback", "api_failed", "parse_failed"]

def test_build_cut_input_splits_creates_priority_and_safe_deployment_outputs(
    tmp_path,
) -> None:
    module = _load_module()
    first2_path = tmp_path / "first2.parquet"
    selected_path = tmp_path / "selected.parquet"
    parsed_path = tmp_path / "parsed.parquet"
    first_group_path = tmp_path / "first_group.parquet"
    media_path = tmp_path / "media.jsonl"
    output_dir = tmp_path / "outputs"

    first2_rows = []
    parsed_rows = []
    for post_id, host, indices in [
        ("1", "data.example-media.test", [0, 1]),
        ("2", "data.example-media.test", [0, 1]),
        ("3", "channel-data.example-media.test", [0, 1]),
        ("4", "data.example-media.test", [0]),
        ("5", "data.example-media.test", [0]),
        ("6", "data.example-media.test", [0, 1]),
    ]:
        for image_index in indices:
            url_index = 0 if post_id == "5" else image_index
            url = f"https://{host}/{post_id}/{url_index}.webp"
            first2_rows.append(
                {
                    "post_id": int(post_id),
                    "image_name": f"{image_index}.webp",
                    "image_index": image_index,
                    "r2_url": url,
                }
            )
            if not (post_id == "6" and image_index == 1):
                parsed_rows.append(
                    {
                        "custom_id": f"{post_id}_{image_index}",
                        "post_id": post_id,
                        "image_index": image_index,
                        "has_watermark": False,
                        "bboxes": "[]",
                    }
                )

    selected_rows = []
    for post_id, host, indices in [
        ("1", "data.example-media.test", [0, 1, 2]),
        ("2", "data.example-media.test", [0, 1]),
        ("3", "channel-data.example-media.test", [0, 1]),
        ("4", "data.example-media.test", [0, 2]),
        ("5", "data.example-media.test", [0, 1]),
        ("6", "data.example-media.test", [0, 1]),
    ]:
        for image_index in indices:
            url_index = 0 if post_id == "5" else image_index
            selected_rows.append(
                {
                    "post_id": int(post_id),
                    "image_index": image_index,
                    "r2_url": f"https://{host}/{post_id}/{url_index}.webp",
                }
            )

    pq.write_table(pa.Table.from_pylist(first2_rows), first2_path)
    pq.write_table(
        pa.Table.from_pylist(parsed_rows, schema=module.PARSED_SCHEMA), parsed_path
    )
    pq.write_table(pa.Table.from_pylist(selected_rows), selected_path)
    pq.write_table(
        pa.Table.from_pylist([{"post_id": "1"}, {"post_id": "4"}]),
        first_group_path,
    )
    media_path.write_text(
        json.dumps({"post_id": "1"})
        + "\n"
        + json.dumps({"post_id": "2"})
        + "\n",
        encoding="utf-8",
    )

    manifest = module.build_cut_input_splits(
        parsed_path=parsed_path,
        first2_path=first2_path,
        selected_images_path=selected_path,
        first_group_path=first_group_path,
        media_jsonl_path=media_path,
        output_dir=output_dir,
    )

    assert manifest["split_counts"] == {
        "1": {"all_routes_posts": 1, "current_deployment_posts": 1},
        "2": {"all_routes_posts": 1, "current_deployment_posts": 1},
        "3": {"all_routes_posts": 2, "current_deployment_posts": 0},
    }
    split1_ids = (output_dir / "split_1_first_batch_hits" / "post_ids.txt").read_text().splitlines()
    split2_ids = (output_dir / "split_2_multilingual_media_items" / "post_ids.txt").read_text().splitlines()
    split3_ids = (output_dir / "split_3_remaining" / "post_ids.txt").read_text().splitlines()
    assert split1_ids == ["1"]
    assert split2_ids == ["2"]
    assert split3_ids == ["3", "5"]

    split3_detection = pd.read_csv(
        output_dir / "split_3_remaining" / "watermark_detection.csv",
        dtype={"custom_id": str},
    )
    assert split3_detection["custom_id"].tolist() == ["3_0", "3_1", "5_0", "5_1"]
    assert (
        output_dir / "split_3_remaining" / "current_deployment" / "post_ids.txt"
    ).read_text().splitlines() == []
    assert (output_dir / "noncontiguous_post_ids.txt").read_text().splitlines() == ["4"]
    assert (output_dir / "incomplete_detection_post_ids.txt").read_text().splitlines() == ["6"]
    assert (output_dir / "routing_required_post_ids.txt").read_text().splitlines() == [
        "3",
        "5",
    ]

def test_run_preparation_combines_parse_and_split_manifests(
    tmp_path, monkeypatch
) -> None:
    module = _load_module()
    merged_path = tmp_path / "merged.jsonl"
    first2_path = tmp_path / "first2.parquet"
    selected_path = tmp_path / "selected.parquet"
    first_group_path = tmp_path / "first_group.parquet"
    media_path = tmp_path / "media.jsonl"
    output_dir = tmp_path / "output"
    recovery_dir = tmp_path / "recovery"
    for path in (
        merged_path,
        first2_path,
        selected_path,
        first_group_path,
        media_path,
    ):
        path.touch()

    def fake_stream_parse_results(**kwargs):
        kwargs["parsed_path"].parent.mkdir(parents=True, exist_ok=True)
        kwargs["parsed_path"].touch()
        kwargs["errors_path"].touch()
        kwargs["recovery_dir"].mkdir(parents=True, exist_ok=True)
        return {"result_rows": 10, "parsed_success_rows": 8, "recovery_rows": 2}

    def fake_build_cut_input_splits(**kwargs):
        kwargs["output_dir"].mkdir(parents=True, exist_ok=True)
        manifest = {"split_counts": {"1": {"all_routes_posts": 8}}}
        (kwargs["output_dir"] / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        return manifest

    monkeypatch.setattr(module, "stream_parse_results", fake_stream_parse_results)
    monkeypatch.setattr(
        module, "build_cut_input_splits", fake_build_cut_input_splits
    )

    manifest = module.run_preparation(
        merged_results_path=merged_path,
        first2_path=first2_path,
        selected_images_path=selected_path,
        first_group_path=first_group_path,
        media_jsonl_path=media_path,
        output_dir=output_dir,
        recovery_dir=recovery_dir,
    )

    assert manifest["result_parsing"]["result_rows"] == 10
    assert manifest["result_parsing"]["recovery_rows"] == 2
    assert manifest["split_counts"]["1"]["all_routes_posts"] == 8
    assert json.loads((output_dir / "manifest.json").read_text(encoding="utf-8")) == manifest

def test_build_argument_parser_accepts_explicit_paths() -> None:
    module = _load_module()
    parser = module.build_argument_parser()
    args = parser.parse_args(
        [
            "--merged-results",
            "merged.jsonl",
            "--first2",
            "first2.parquet",
            "--selected-images",
            "selected.parquet",
            "--first-group",
            "first.parquet",
            "--media-jsonl",
            "media.jsonl",
            "--output-dir",
            "output",
            "--recovery-dir",
            "recovery",
        ]
    )

    assert args.merged_results == Path("merged.jsonl")
    assert args.output_dir == Path("output")
    assert args.recovery_batch_size == 50000
