# Gallery First2 R2 Batch 提交计划

## 目标

将已上传到 `gs://demo-batch-bucket/input/watermark_detect/gallery_first2_r2_20260716/`
的16个JSONL，以模型 `gemini-3.1-flash-lite` 提交到项目 `kokorolab` 的
Vertex AI全局端点，并汇总全部任务资源名称。

## 安全步骤

1. 提交前检查本地并发提交进程以及云端同批次任务，避免重复创建。
2. 复用GCS中已完整上传且大小一致的对象，不重新生成JSONL。
3. 逐个创建任务；如果中途失败，从Vertex AI实际任务列表核对后再继续。
4. 提交完成后回查任务名称、状态和数量，并记录运行结果。

## 已知修正

此前使用的 `gemini-3.1-flash-lite-preview` 不存在；本轮固定使用已验证可访问且
支持Batch inference的 `gemini-3.1-flash-lite`。
