# Gallery Cut Input Splits Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 将两轮 Gemini 水印标注转换为 `post_crop_pipeline.py` 可读取的检测 CSV，按两个外部 post 集合优先级拆成三组，并生成可靠的 post metadata、post ID 名单及第三轮恢复标注输入。

**Architecture:** 新增一个可复跑的流式准备脚本。脚本逐行解析 Gemini JSONL，并调用现有 `WatermarkDetectTask` 生成严格的布尔值和 `[0,1]` bbox；使用 DuckDB/Parquet 对大表做 post 级集合运算和真实 R2 图片索引汇总；把当前单域部署可直接处理的 post 与需要多源路由支持的 post 分开，避免把不兼容输入误放入生产目录。

**Tech Stack:** Python 3.10、标准库 CSV/JSON、DuckDB、PyArrow、pytest、现有 `WatermarkDetectTask`。

---

### Task 1: 固化数据契约和小型测试夹具

**Files:**
- Create: `tests/test_prepare_gallery_cut_inputs.py`
- Reference: `Gemini/tasks/watermark_detect.py`
- Reference: `F:/examplecorp/cut-codex-r2-audit/post_crop_pipeline.py`

**Step 1: Write the failing tests**

覆盖以下行为：候选回答被解析成严格 CSV 行；promptFeedback/API status/不可解析文本进入恢复集合；重复 URL 的 0/1 样本可安全复制；三组 post 优先级为 `第一批 > multilingual media > remaining`；只有连续索引且路由兼容的 post 进入当前部署目录。

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_prepare_gallery_cut_inputs.py -q`

Expected: FAIL，因为 `Gemini.prepare_gallery_cut_inputs` 尚不存在。

### Task 2: 实现流式 Gemini 结果解析与第三批恢复输入

**Files:**
- Create: `Gemini/prepare_gallery_cut_inputs.py`
- Test: `tests/test_prepare_gallery_cut_inputs.py`

**Step 1: Implement minimal parsing helpers**

逐行读取 `merged_results.jsonl`，提取候选文本并调用 `WatermarkDetectTask.parse_response()`；成功行写入暂存 Parquet，失败行记录 `custom_id`、失败类型和原请求。

**Step 2: Build recovery-v3 JSONL**

把第二轮仍为 promptFeedback、API failure 或任务解析失败的请求写入：
`Gemini/jsonl/watermark_detect/gallery_first2_r2_20260716_recovery_v3/WatermarkDetectTask_recovery_batch_001.jsonl`。

**Step 3: Run focused tests**

Run: `python -m pytest tests/test_prepare_gallery_cut_inputs.py -q`

Expected: PASS。

### Task 3: 构建权威 post 分组和真实图片 metadata

**Files:**
- Modify: `Gemini/prepare_gallery_cut_inputs.py`
- Test: `tests/test_prepare_gallery_cut_inputs.py`

**Step 1: Build three priority sets**

第一组使用 `gallery_category_tag_cover_first_batch_hits_20260716.parquet` 的唯一 `post_id`；第二组流式读取用户指定的 `1media_items_t2i.jsonl`，再减去第一组；第三组为 Gemini post 全集减去前两组。

**Step 2: Derive post metadata from actual R2 images**

从 `selected_uncut_images.parquet` 按 post 汇总实际 `(post_id,image_index)`；仅对从 0 开始连续的索引生成 `downloaded_count=count(*)`，不直接采用存在冲突的 `posts.parquet.downloaded_count`。

**Step 3: Classify deployment compatibility**

只有全部图片 URL 精确符合 `https://data.example-media.test/{post_id}/{image_index}.webp` 的 post 进入 `current_deployment`；其他 post 输出到 `routing_required` 清单，不伪装成可直接生产运行。

### Task 4: 生成三份裁切输入和 post ID 名单

**Files:**
- Create locally (Git ignored): `Gemini/output/watermark_detect/gallery_first2_r2_20260716_cut_inputs_20260720/`

**Step 1: Write full split artifacts**

每组写入 `watermark_detection.csv`、`post_metadata.parquet`、`post_ids.txt` 和 `source_routes.parquet`。

**Step 2: Write current-deployment artifacts**

每组的 `current_deployment/` 只包含单域路由兼容、图片索引连续、检测样本完整的 `watermark_detection.csv`、`post_metadata.parquet` 和 `post_ids.txt`。

**Step 3: Preserve quarantines**

输出 `routing_required_post_ids.txt`、`noncontiguous_post_ids.txt`、`incomplete_detection_post_ids.txt`，防止这些 post 被误当成可启动输入。

### Task 5: 对账、清单和独立验证

**Files:**
- Create locally (Git ignored): `Gemini/output/watermark_detect/gallery_first2_r2_20260716_cut_inputs_20260720/manifest.json`
- Create: `docs/agent_records/2026-07-20-gallery-cut-input-splits.md`

**Step 1: Validate counts and disjointness**

验证三组 post 两两不交、并集等于可用 Gemini post；每个检测 `custom_id` 唯一；每个 metadata post 在对应检测/名单中；bbox、布尔值和 image index 全部符合裁切仓库契约。

**Step 2: Validate recovery-v3**

验证第三批 `custom_id` 唯一、均来自前两轮未得到可解析回答的请求，且请求结构与 recovery-v2 一致。

**Step 3: Run the full test suite**

Run: `python -m py_compile Gemini/prepare_gallery_cut_inputs.py`

Run: `python -m pytest -q`

Expected: 所有测试通过。

**Step 4: Commit only tracked code/tests/docs**

保留现有 `Batch_Launcher.ipynb` 和其他用户改动；只暂存本计划、准备脚本、测试与最终记录，提交并推送到当前专用分支。

