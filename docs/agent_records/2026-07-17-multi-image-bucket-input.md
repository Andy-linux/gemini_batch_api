# 2026-07-17 多图片前缀输入改造记录

- 基线：原目录没有 Git 仓库；已建立只跟踪源码与文档的 `main` 基线。
- 大文件策略：忽略 `cut/`、`Gemini/jsonl/`、`Gemini/output/` 及 `input` 下的数据文件，避免把约 32 GB 运行产物和 218 MB 输入误入普通 Git 对象。
- 远端：已创建私有仓库 `Andy-linux/gemini_batch_api` 并推送 `main`。
- 工作分支：`input/gallery-first2-r2-20260716`。
- 当前里程碑：实现计划已固化，下一步以测试驱动方式增加按行 GCS 路由、流式生成和输入准备工具。

## 路由与流式生成里程碑

- `WorkflowManager` 已兼容单桶、hostname 映射和逐行完整 `gs://` URI。
- JSONL 改为边生成边写入，并新增大型 CSV 分块入口 `generate_from_csv()`。
- 新增输入准备 CLI，默认拒绝覆盖已有目标，并在未知域名时删除半成品。
- 验证：`python -m pytest tests/test_workflow.py tests/test_prepare_mapped_input.py -v`，9 项通过。
