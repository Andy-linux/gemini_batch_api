```
┌─────────────────────────────────────────────────────────────────────────┐
│                          前置数据准备                                    │
│                                                                         │
│  CSV 文件（必须包含列；支持逐行映射到不同 GCS 前缀）                    │
│  ┌──────────────┬──────────────────────────────────────────────────┐   │
│  │  custom_id   │  图片唯一标识（缺失时 fallback 到 id / 行索引）  │   │
│  │  url         │  图片完整 URL（用于提取路径拼 GCS URI）          │   │
│  └──────────────┴──────────────────────────────────────────────────┘   │
│                                                                         │
│  GCS Bucket（图片已预先上传）                                            │
│  gs://<image_bucket>/<prefix>/<path>   ← url 的 path 部分拼接到此      │
└───────────────────────────┬─────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       WorkflowManager 初始化                            │
│                                                                         │
│  task_name = "watermark_detect"                                         │
│  image_bucket = "gs://my-bucket/images"                                 │
│                                                                         │
│  _load_task()                                                           │
│    "watermark_detect" → WatermarkDetectTask()                           │
│    动态 importlib.import_module("Gemini.tasks.watermark_detect")        │
└───────────────────────────┬─────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│       generate() / generate_from_csv()  →  流式生成 JSONL 请求文件      │
│                                                                         │
│  1. input_filter(df)      ← BaseTask 默认：直接透传，不过滤              │
│                                                                         │
│  2. prepare_inputs(df)    ← 每行 yield：                                │
│     { custom_id, url, image_name, row_data }                           │
│                                                                         │
│  3. 每条请求组装                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  systemInstruction                                              │   │
│  │    "你是一个水印识别专家…顺序为 [y_min, x_min, y_max, x_max]…" │   │
│  │                                                                 │   │
│  │  contents[0].parts                                              │   │
│  │    [0] text: "请识别图中的水印，返回归一化坐标。"               │   │
│  │    [1] fileData: { fileUri: "gs://bucket/.../img.webp",         │   │
│  │                    mimeType: "image/webp" }                     │   │
│  │                                                                 │   │
│  │  generationConfig                                               │   │
│  │    temperature: 0.0 / maxOutputTokens: 256                      │   │
│  │    thinkingBudget: 0 / mediaResolution: HIGH                    │   │
│  │                                                                 │   │
│  │  safetySettings: 全部 OFF                                       │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  4. 写出 JSONL  →  Gemini/jsonl/watermark_detect/                       │
│     每文件 ≤ 100,000 条，文件名 WatermarkDetectTask_batch_001.jsonl     │
└───────────────────────────┬─────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│               外部脚本（用户手动触发，顺序执行）                         │
│                                                                         │
│  submit_batch_job.py    上传 JSONL → GCS，提交 batchPredictionJob       │
│         ↓                                                               │
│  monitor_batch_jobs.py  Rich UI 轮询任务状态，等待完成                  │
│         ↓                                                               │
│  download_results.py    增量拉取结果 JSONL → Gemini/output/             │
└───────────────────────────┬─────────────────────────────────────────────┘
                            │  Gemini/output/.../result_*.jsonl
                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   parse_results()  →  解析结果                          │
│                                                                         │
│  递归扫描 local_output_dir，逐行读取 JSONL                              │
│                                                                         │
│  每行结构：                                                             │
│  { custom_id, response: { candidates[0].content.parts[0].text,         │
│                           usageMetadata, modelVersion } }               │
│                                                                         │
│  text_response = candidates[0].content.parts[0].text  ← 模型原始输出   │
│  metadata      = { model_version, input_tokens,                         │
│                    output_tokens, total_tokens, cost_usd }              │
│                                                                         │
│  → 调用 task.parse_response(text_response, {"custom_id": ...})         │
└───────────────────────────┬─────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              WatermarkDetectTask.parse_response()                       │
│                                                                         │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  _parse_vlm_response()                                           │  │
│  │                                                                  │  │
│  │  模型可能输出的格式（均能处理）：                                 │  │
│  │    正常  →  [(34, 12, 890, 567), (2, 1, 4, 3)]                  │  │
│  │    浮点  →  [(0.034, 0.012, 0.890, 0.567)]   ← 自动×999 缩放   │  │
│  │    无印  →  "无水印" / "[]" / "no watermark"                    │  │
│  │    混合  →  含说明文字 + 坐标                                    │  │
│  │                                                                  │  │
│  │  步骤：                                                          │  │
│  │  1. 检测负向关键词（NEGATIVE_HINTS）                             │  │
│  │     若无坐标且含负向词 → 返回 "[]"                              │  │
│  │                                                                  │  │
│  │  2. regex 提取所有四元组                                         │  │
│  │     r"[\(\[]\s*(-?\d+(?:\.\d+)?){×4}\s*[\)\]]"                 │  │
│  │                                                                  │  │
│  │  3. _normalize_space()  对每个四元组：                           │  │
│  │     · max ≤ 1.0  → ×999  (0-1 浮点空间)                        │  │
│  │     · max ≤ 1000 → 取整  (0-1000 整数空间)                      │  │
│  │     · 负值/超界  → 丢弃                                         │  │
│  │     · y1>y2 或 x1>x2 → 自动 swap                               │  │
│  │     · 输出 (y1, x1, y2, x2)  clamp 到 [0, 999]                 │  │
│  │                                                                  │  │
│  │  4. 格式化为 "[(y1, x1, y2, x2), ...]"  → bbox_raw             │  │
│  └──────────────────────────┬───────────────────────────────────────┘  │
│                             │ bbox_raw                                  │
│                             ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  postprocess_bboxes(bbox_raw)          postprocess.py            │  │
│  │                                                                  │  │
│  │  1. parse_bbox_string()                                          │  │
│  │     regex 解析 → List[(y1,x1,y2,x2)]  整数，0-999 空间          │  │
│  │     y1>y2 / x1>x2 → 自动 swap                                   │  │
│  │                                                                  │  │
│  │  2. merge_overlapping()                                          │  │
│  │     贪心聚类：只要两框有重叠就合并为外接矩形，循环直到稳定       │  │
│  │                                                                  │  │
│  │  3. expand_small()   (per bbox)                                  │  │
│  │     宽或高 < 50 → 各方向扩展 20（防止过紧框）                   │  │
│  │                                                                  │  │
│  │  4. expand_to_edge() (per bbox)                                  │  │
│  │     距边缘 ≤ 50 → 贴边扩展到 0 或 999                           │  │
│  │                                                                  │  │
│  │  5. normalise()                                                  │  │
│  │     每个值 ÷ 1000，保留 4 位小数，clamp [0, 1]                  │  │
│  │     输出 [y_min, x_min, y_max, x_max]  浮点，0-1 空间           │  │
│  └──────────────────────────┬───────────────────────────────────────┘  │
└───────────────────────────  │  ─────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           最终输出                                      │
│                                                                         │
│  parse_results() 返回 pandas DataFrame，每行一条记录：                  │
│                                                                         │
│  ┌─────────────────┬────────────────────────────────────────────────┐  │
│  │  custom_id      │  原始图片标识                                  │  │
│  │  has_watermark  │  bool — 是否有水印                             │  │
│  │  bboxes         │  [[y_min,x_min,y_max,x_max], ...]  归一化 0-1 │  │
│  │  scores         │  [1.0, 1.0, ...]  — Gemini 无置信度，固定 1.0 │  │
│  │  bbox_raw       │  后处理前的标准化字符串，用于 debug            │  │
│  │  raw_response   │  模型原始文本输出，用于 debug                  │  │
│  │  model_version  │  模型版本字符串                                │  │
│  │  input_tokens   │  本条请求输入 token 数                         │  │
│  │  output_tokens  │  本条请求输出 token 数                         │  │
│  │  total_tokens   │  合计 token 数                                 │  │
│  │  cost_usd       │  本条请求费用（美元）                          │  │
│  ├─────────────────┼────────────────────────────────────────────────┤  │
│  │  error          │  仅在解析失败时出现，其余字段为 None           │  │
│  └─────────────────┴────────────────────────────────────────────────┘  │
│                                                                         │
│  calculate_total_cost(df)  →  汇总统计：总 token、总费用、按模型分组   │
└─────────────────────────────────────────────────────────────────────────┘
```
