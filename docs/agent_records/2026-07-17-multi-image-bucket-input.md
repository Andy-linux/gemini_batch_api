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

## 输入与 Notebook 里程碑

- 已生成本地规范化输入 `input/gallery_first2_r2_delivery_snapshot_20260716_mapped.csv`，共 3,126,259 行；原始交付快照未修改。
- 已生成并纳入 Git 的映射配置与清单；大型 CSV 继续由 `.gitignore` 排除。
- 唯一性检查：3,126,259 个 `custom_id` 全部唯一。
- 表格抽样检查：`custom_id/post_id/image_name/image_index/url` 五列可正常读取。
- 五域名真实数据冒烟生成 5 条 JSONL 请求，映射后的 5 个 GCS 样本对象均存在。
- `Batch_Launcher.ipynb` 已切换到新输入、五域名映射、200,000 请求分片和 100,000 行 CSV chunk。

## 最终验证

- `python -m pytest tests -v`：10 项通过，0 失败。
- Python 编译检查：通过。
- `prepare_mapped_input.py`、提交、监控、下载四个 CLI 的 `--help`：均正常退出。
- Notebook 旧执行输出已清空，避免把旧 `channel25_004` 状态误认为本次配置。
- 未执行真实 Vertex AI 提交；当前状态停在可生成 JSONL、可启动提交之前。
- 环境提示：当前 Python 3.10.8 的 `requests` 依赖版本有兼容性警告，Google API Core 也提示后续应升级到 Python 3.11+；本次 CLI 检查未受影响。
