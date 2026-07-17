# Gemini Batch API

用 Google Gemini（Vertex AI）对海量图片做批量视觉推理的工具包。支持插件式任务扩展，目前内置两个任务：图片分类和水印检测。

---

## 项目是什么

对存放在 GCS 上的大规模图片数据集，以异步批量方式调用 Gemini 视觉模型，获取结构化标注结果（分类标签 / 水印坐标），费用相比在线 API 低约 50%。

**内置任务**

| 任务名 | 说明 | 输出 |
|---|---|---|
| `image_category` | 将图片分为 12 个内容类别（单人插画、群像、漫画……） | `category_number`, `category_name` |
| `watermark_detect` | 检测图片中的水印，输出归一化 bbox | `has_watermark`, `bboxes`, `scores` |

---

## 架构

```
CSV 输入 → generate() → JSONL
                            ↓
                    submit_batch_job.py  →  Vertex AI Batch Job（GCS 上）
                            ↓
                    monitor_batch_jobs.py（Rich 终端 UI）
                            ↓
                    download_results.py  →  本地 JSONL 结果
                            ↓
                    parse_results()      →  pandas DataFrame / CSV
```

---

## 数据准备

**1. 图片上传到 GCS**

图片必须已经存放在 GCS Bucket 中，格式建议 `webp`。路径形如：

```
gs://your-bucket/your-prefix/12345.webp
```

**2. 准备输入 CSV**

CSV 至少包含以下两列：

| 列名 | 说明 |
|---|---|
| `custom_id` | 图片唯一 ID（如 post_id） |
| `url` | 图片的原始 URL（用于提取路径，拼接 GCS URI） |

示例（`csv/to_process.csv`）：

```csv
custom_id,url
19,https://example.com/images/19.webp
20,https://example.com/images/20.webp
```

单桶模式下，`url` 的 path 部分会拼接到 `image_bucket`。多来源模式可向
`WorkflowManager` 传入 `image_bucket_map`，按每行 URL hostname 选择不同的
GCS 桶/前缀；`url` 也可以直接是完整 `gs://` URI。

```python
IMAGE_BUCKET_MAP = {
    "source-a.example.com": "gs://your-bucket/prefix-a",
    "source-b.example.com": "gs://your-bucket/prefix-b",
}

manager = WorkflowManager(
    task_name="watermark_detect",
    image_bucket_map=IMAGE_BUCKET_MAP,
    run_id="run_001",
)
```

**3. GCP 环境**

- 已配置 `gcloud auth application-default login`，或在 GCE / Colab 上使用服务账号
- 已启用 Vertex AI API 和 Cloud Storage API
- 对目标 Bucket 有读写权限

**4. 安装依赖**

```bash
pip install google-genai google-cloud-storage pandas rich
```

---

## 如何运行

打开 `Batch_Launcher.ipynb`，按顺序执行以下步骤：

### Step 1 — 配置

```python
TASK_NAME    = "watermark_detect"   # 或 "image_category"
RUN_ID       = "run_001"            # 用于隔离不同批次
PROJECT_ID   = "your-gcp-project"
LOCATION     = "global"
MODEL_ID     = "gemini-2.5-flash-lite"
IMAGE_BUCKET_MAP = {
    "source-a.example.com": "gs://your-bucket/prefix-a",
    "source-b.example.com": "gs://your-bucket/prefix-b",
}
INPUT_CSV    = "csv/to_process.csv"
```

### Step 2 — 生成 JSONL

```python
jsonl_files = manager.generate_from_csv(
    INPUT_CSV,
    batch_size=200000,
    chunksize=100000,
)
```

大型 CSV 会分块读取并流式写入，不会把全部请求堆积在内存中。生成到
`Gemini/jsonl/{TASK_NAME}/{RUN_ID}/`；如果目录中已存在同名请求文件，
程序会拒绝覆盖并要求更换 `RUN_ID`。

### Step 3 — 提交任务

```bash
python Gemini/submit_batch_job.py \
    --input Gemini/jsonl/watermark_detect/run_001 \
    --output_bucket gs://your-bucket/output/watermark_detect/run_001 \
    --staging_bucket gs://your-bucket/input/watermark_detect/run_001 \
    --model gemini-2.5-flash-lite \
    --project your-gcp-project \
    --location global
```

### Step 4 — 监控

```bash
python Gemini/monitor_batch_jobs.py \
    --list \
    --project your-gcp-project \
    --location global
```

### Step 5 — 下载结果

```bash
python Gemini/download_results.py \
    --bucket gs://your-bucket/output/watermark_detect/run_001 \
    --output_dir Gemini/output/watermark_detect/run_001
```

### Step 6 — 解析结果

```python
result_df = manager.parse_results("Gemini/output/watermark_detect/run_001")
result_df.to_csv("results.csv", index=False)
```

**`watermark_detect` 输出列：**

| 列 | 说明 |
|---|---|
| `custom_id` | 图片 ID |
| `has_watermark` | 是否有水印 |
| `bboxes` | 归一化坐标列表 `[[x1,y1,x2,y2], ...]`，值域 0–1 |
| `scores` | 置信度（固定为 1.0） |
| `bbox_raw` | 模型原始坐标字符串 |
| `input_tokens` / `output_tokens` / `cost_usd` | Token 用量与费用 |

---

## 添加新任务

在 `Gemini/tasks/` 下新建 `my_task.py`，继承 `BaseTask` 并实现 5 个方法：

```python
from .base_task import BaseTask

class MyTaskTask(BaseTask):
    def get_system_instruction(self) -> str: ...
    def get_generation_config(self) -> dict: ...
    def prepare_inputs(self, df): ...
    def make_request_parts(self, input_item, gcs_prefix): ...
    def parse_response(self, response_text, original_input): ...
```

然后在 Notebook 中设置 `TASK_NAME = "my_task"` 即可，无需修改框架代码。

---

## 目录结构

```
gemini_batch_api/
├── Batch_Launcher.ipynb
├── README.md
├── AGENTS.md
└── Gemini/
    ├── submit_batch_job.py
    ├── monitor_batch_jobs.py
    ├── download_results.py
    ├── core/
    │   ├── workflow.py       # WorkflowManager
    │   └── pricing.py        # Token 定价
    └── tasks/
        ├── base_task.py          # 抽象基类
        ├── postprocess.py        # 水印 bbox 后处理
        ├── image_category.py     # 图片分类任务
        └── watermark_detect.py   # 水印检测任务
```
