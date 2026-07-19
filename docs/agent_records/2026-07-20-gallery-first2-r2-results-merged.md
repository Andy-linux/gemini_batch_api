# Gallery First2 R2 两批结果下载与合并记录

日期：2026-07-20

## 处理范围

- 原始批次：16 个任务，使用本地已下载且可解析的结果目录
  `Gemini/output/watermark_detect/gallery_first2_r2_20260716_recovery_v2/successful`
- 恢复批次：29 个任务，从
  `gs://demo-batch-bucket/output/watermark_detect/gallery_first2_r2_20260716_recovery_v2/`
  下载到
  `Gemini/output/watermark_detect/gallery_first2_r2_20260716_recovery_v2/raw`

## 合并结果

输出目录：
`Gemini/output/watermark_detect/gallery_first2_r2_20260716_merged`

- `merged_results.jsonl`：两批最终结果合并，3,126,259 行
- `merged_successful_results.jsonl`：包含可解析候选回答，3,091,389 行
- `prompt_feedback_results.jsonl`：安全反馈/空候选，34,712 行
- `api_failed_results.jsonl`：API 失败，158 行
- `failed_results.jsonl`：以上两类不可解析结果合计，34,870 行
- `merge_manifest.json`：来源、数量和校验记录

## 校验

- 合并总行数：3,126,259
- 唯一 `custom_id`：3,126,259
- 重复 `custom_id`：0
- 成功 + promptFeedback + API 失败 = 3,126,259

