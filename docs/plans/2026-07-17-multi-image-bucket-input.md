# Multi-Image-Bucket Input Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 让一次 Gemini Batch 运行能够从同一 CSV 的每一行解析不同的 R2 域名，并映射到对应的 GCS 桶/前缀，同时为 312 万行输入提供低内存的流式生成、统一提交和统一回收。

**Architecture:** `WorkflowManager` 保留单一 `image_bucket` 的向后兼容模式，并新增按 hostname 路由的 `image_bucket_map`。请求不再全部堆积在内存中，而是边生成边写入分片 JSONL；大型 CSV 通过 `generate_from_csv()` 分块读取。独立的输入准备脚本将交付快照规范化为任务所需的 `custom_id/post_id/image_name/image_index/url`，并生成带哈希、行数及域名统计的清单。

**Tech Stack:** Python 3.10+、pandas、pytest、标准库 csv/hashlib/json、Google Gen AI SDK、Jupyter Notebook

---

### Task 1: 按行解析多 GCS 路由

**Files:**
- Modify: `Gemini/core/workflow.py`
- Test: `tests/test_workflow.py`

**Step 1: 编写失败测试**

覆盖以下场景：

```python
def test_generate_routes_each_http_host_to_its_gcs_prefix(tmp_path):
    routes = {
        "data.example-media.test": "demo-batch-bucket/media",
        "mediapicks-fvck.example-media.test": "gs://demo-batch-bucket/fvck",
    }
    # 两行输入应分别产生两个不同的 fileUri。

def test_generate_rejects_unmapped_http_host_before_submission(tmp_path):
    # 配置了 image_bucket_map 后，未知 hostname 必须抛出 ValueError。

def test_generate_accepts_complete_gcs_uri_per_row(tmp_path):
    # gs://bucket/prefix/object.webp 应原样进入 fileUri。
```

**Step 2: 运行测试并确认失败**

Run:

```bash
pytest tests/test_workflow.py -v
```

Expected: FAIL，原因是 `WorkflowManager` 尚无 `image_bucket_map` 和按行路由。

**Step 3: 实现最小路由能力**

在 `WorkflowManager.__init__()` 增加：

```python
image_bucket: str = "",
image_bucket_map: Optional[Dict[str, str]] = None,
```

新增私有方法：

```python
def _normalize_gcs_base(self, path: str) -> str:
    normalized = path.strip().replace("gs://", "", 1).strip("/")
    if not normalized:
        raise ValueError("GCS 路径不能为空")
    return f"gs://{normalized}"

def _resolve_gcs_image_base(self, input_item: Dict[str, Any]) -> str:
    url = str(input_item.get("url", "")).strip()
    parsed = urlparse(url)

    if parsed.scheme == "gs" and parsed.netloc:
        return f"gs://{parsed.netloc}"

    if self.image_bucket_map:
        hostname = (parsed.hostname or "").lower()
        if hostname not in self.image_bucket_map:
            raise ValueError(f"未配置图片域名映射: {hostname or url}")
        return self.image_bucket_map[hostname]

    return self.default_gcs_image_base
```

生成单条请求时，对每个 `input_item` 单独调用解析器，再传入任务的 `make_request_parts()`。

**Step 4: 运行测试并确认通过**

Run:

```bash
pytest tests/test_workflow.py -v
```

Expected: 新增路由测试全部 PASS。

**Step 5: 提交并推送里程碑**

```bash
git add Gemini/core/workflow.py tests/test_workflow.py docs/agent_records
git commit -m "feat: route batch images across GCS prefixes"
git push -u origin input/gallery-first2-r2-20260716
```

### Task 2: 流式生成大型 JSONL

**Files:**
- Modify: `Gemini/core/workflow.py`
- Modify: `tests/test_workflow.py`

**Step 1: 编写失败测试**

```python
def test_generate_streams_requests_into_numbered_files(tmp_path):
    # 5 条输入、batch_size=2，应生成 2/2/1 三个文件且顺序正确。

def test_generate_from_csv_preserves_batch_numbering_across_chunks(tmp_path):
    # chunksize=2、batch_size=3 时不能覆盖之前分片。

def test_failed_route_removes_partial_jsonl_files(tmp_path):
    # 后段出现未知域名时，不保留可被误提交的半成品。
```

**Step 2: 运行测试并确认失败**

Run:

```bash
pytest tests/test_workflow.py -v
```

Expected: FAIL，当前实现将全部请求放入 `requests` 列表且无 CSV 分块入口。

**Step 3: 实现流式写入**

拆出：

```python
def _iter_requests(self, input_frames: Iterator[pd.DataFrame]) -> Iterator[Dict[str, Any]]:
    ...

def _write_request_files(
    self,
    requests: Iterator[Dict[str, Any]],
    batch_size: int,
) -> List[str]:
    ...
```

公开方法保持兼容：

```python
def generate(self, input_df: pd.DataFrame, batch_size: int = 100000) -> List[str]:
    return self._generate_from_frames(iter([input_df]), batch_size)

def generate_from_csv(
    self,
    input_csv: str,
    batch_size: int = 100000,
    chunksize: int = 100000,
) -> List[str]:
    frames = pd.read_csv(input_csv, chunksize=chunksize)
    return self._generate_from_frames(frames, batch_size)
```

发生异常时关闭文件并删除本次创建的 `TaskName_batch_*.jsonl`，防止误提交。

**Step 4: 运行测试并确认通过**

Run:

```bash
pytest tests/test_workflow.py -v
```

Expected: 所有流式和回滚测试 PASS。

**Step 5: 提交并推送里程碑**

```bash
git add Gemini/core/workflow.py tests/test_workflow.py docs/agent_records
git commit -m "feat: stream large CSV inputs into batch files"
git push
```

### Task 3: 规范化交付快照并记录映射

**Files:**
- Create: `Gemini/prepare_mapped_input.py`
- Create: `tests/test_prepare_mapped_input.py`
- Create: `input/gallery_first2_r2_delivery_snapshot_20260716.mapping.json`
- Create: `input/README.md`

**Step 1: 编写失败测试**

```python
def test_prepare_input_renames_url_and_builds_stable_custom_id(tmp_path):
    # r2_url -> url，custom_id 使用 post_id_image_index。

def test_prepare_input_rejects_unknown_domain_atomically(tmp_path):
    # 未知域名时输出文件不存在，不能留下半成品。

def test_prepare_input_manifest_contains_counts_routes_and_hashes(tmp_path):
    # 清单包含总行数、逐域名行数、映射、源/目标 SHA-256。
```

**Step 2: 运行测试并确认失败**

Run:

```bash
pytest tests/test_prepare_mapped_input.py -v
```

Expected: FAIL，准备脚本尚不存在。

**Step 3: 实现流式输入准备 CLI**

CLI：

```bash
python Gemini/prepare_mapped_input.py \
  --input "<source.csv>" \
  --output "input/gallery_first2_r2_delivery_snapshot_20260716_mapped.csv" \
  --mapping "input/gallery_first2_r2_delivery_snapshot_20260716.mapping.json" \
  --manifest "input/gallery_first2_r2_delivery_snapshot_20260716_mapped.manifest.json"
```

输出列：

```text
custom_id,post_id,image_name,image_index,url
```

映射配置：

```json
{
  "data.example-media.test": "gs://demo-batch-bucket/media",
  "channel-data.example-media.test": "gs://demo-batch-bucket/media-channel-data",
  "mediapicks-fvck.example-media.test": "gs://demo-batch-bucket/fvck",
  "gallery-bondage-bukkake-lesbian-shemale.example-media.test": "gs://demo-batch-bucket/gallery-bbls",
  "gallery-model.example-media.test": "gs://demo-batch-bucket/gallery-model"
}
```

写入 `.tmp` 文件，只有全部行通过验证后才原子替换目标 CSV。

**Step 4: 运行测试并确认通过**

Run:

```bash
pytest tests/test_prepare_mapped_input.py -v
```

Expected: 所有准备脚本测试 PASS。

**Step 5: 提交并推送里程碑**

```bash
git add Gemini/prepare_mapped_input.py tests/test_prepare_mapped_input.py input/README.md input/*.json docs/agent_records
git commit -m "feat: prepare auditable multi-bucket CSV inputs"
git push
```

### Task 4: 将 Notebook 配置为本次可启动运行

**Files:**
- Modify: `Batch_Launcher.ipynb`
- Modify: `README.md`
- Modify: `WATERMARK_FLOW.md`

**Step 1: 编写配置检查测试**

在 `tests/test_notebook_config.py` 检查：

```python
def test_notebook_uses_multi_bucket_mapping_and_chunked_generation():
    # 断言 5 个 hostname、目标前缀、目标 INPUT_CSV、generate_from_csv 均存在。
```

**Step 2: 运行测试并确认失败**

Run:

```bash
pytest tests/test_notebook_config.py -v
```

Expected: FAIL，Notebook 仍指向旧的单桶 channel 输入。

**Step 3: 更新启动配置**

设置：

```python
RUN_ID = "gallery_first2_r2_20260716"
CONTROL_BUCKET = "demo-batch-bucket"
INPUT_CSV = os.path.join(
    "input",
    "gallery_first2_r2_delivery_snapshot_20260716_mapped.csv",
)
BATCH_SIZE = 200000
CSV_CHUNK_SIZE = 100000
```

传入五域名 `IMAGE_BUCKET_MAP`，并将生成调用改为：

```python
jsonl_files = manager.generate_from_csv(
    INPUT_CSV,
    batch_size=BATCH_SIZE,
    chunksize=CSV_CHUNK_SIZE,
)
```

`STAGING_GCS` 和 `OUTPUT_GCS` 只依赖 `CONTROL_BUCKET`，不再从单一图片前缀推导。

**Step 4: 运行测试并确认通过**

Run:

```bash
pytest tests/test_notebook_config.py -v
```

Expected: PASS。

**Step 5: 提交并推送里程碑**

```bash
git add Batch_Launcher.ipynb README.md WATERMARK_FLOW.md tests/test_notebook_config.py docs/agent_records
git commit -m "docs: configure gallery multi-bucket launch"
git push
```

### Task 5: 生成并验证本地 312 万行输入

**Files:**
- Create locally, ignored by Git: `input/gallery_first2_r2_delivery_snapshot_20260716_mapped.csv`
- Create and track: `input/gallery_first2_r2_delivery_snapshot_20260716_mapped.manifest.json`

**Step 1: 执行输入准备**

Run:

```bash
python Gemini/prepare_mapped_input.py \
  --input "D:\workspace\2.5数据收集\gallery二次探索\out\gallery_first2_r2_delivery_snapshot_20260716\first2_r2_delivery_snapshot.csv" \
  --output "input/gallery_first2_r2_delivery_snapshot_20260716_mapped.csv" \
  --mapping "input/gallery_first2_r2_delivery_snapshot_20260716.mapping.json" \
  --manifest "input/gallery_first2_r2_delivery_snapshot_20260716_mapped.manifest.json"
```

Expected: 3,126,259 行，5 个 hostname，无未知来源。

**Step 2: 验证 CSV 结构与统计**

检查：

- 表头严格为 `custom_id,post_id,image_name,image_index,url`
- 数据行数为 3,126,259
- 五域名计数与源文件一致
- `custom_id` 不为空
- 源和目标 SHA-256 已写入清单
- 用 `@oai/artifact-tool` 导入小型抽样，检查表格字段和值可读

**Step 3: 小规模启动前冒烟**

从规范化 CSV 取跨 5 个域名的样本，调用 `WorkflowManager.generate_from_csv()`：

- 确认每行 `fileUri` 与映射一致
- 确认分片命名正确
- 不调用实际 Vertex AI 提交

**Step 4: 提交清单并推送里程碑**

```bash
git add input/*.json docs/agent_records
git commit -m "data: record gallery mapped input manifest"
git push
```

### Task 6: 最终回归与分支交付

**Files:**
- Modify: `docs/agent_records/2026-07-17-multi-image-bucket-input.md`

**Step 1: 完整测试**

Run:

```bash
pytest tests -v
```

Expected: 0 failures。

**Step 2: Python 编译检查**

Run:

```bash
python -m py_compile Gemini/core/*.py Gemini/tasks/*.py Gemini/*.py
```

Expected: exit code 0。

**Step 3: CLI 帮助检查**

Run:

```bash
python Gemini/prepare_mapped_input.py --help
python Gemini/submit_batch_job.py --help
python Gemini/monitor_batch_jobs.py --help
python Gemini/download_results.py --help
```

Expected: 全部 exit code 0。

**Step 4: 检查 Git 范围**

Run:

```bash
git status --short
git log --oneline --decorate -8
git ls-files input
```

Expected: 工作树干净；大 CSV 不进入 Git；映射配置和清单已跟踪。

**Step 5: 记录并推送最终状态**

```bash
git add docs/agent_records
git commit -m "chore: record multi-bucket launch verification"
git push
```

