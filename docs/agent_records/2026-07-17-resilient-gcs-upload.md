# GCS 大文件上传修复记录

## 结果

- `Gemini/submit_batch_job.py` 的上传请求现使用 600 秒单次超时和 3600 秒重试截止时间。
- 大文件使用 8 MiB 分块的可恢复上传，降低慢速网络下单个分块重传的成本。
- 重跑时会检查远端同名对象；字节数与本地一致则跳过上传，大小不一致才覆盖重传。
- `Batch_Launcher.ipynb` 使用 `python -u` 实时显示输出，并显式传递上述上传参数。
- 未执行真实GCS上传或Vertex AI任务创建。

## 验证

- `python -m pytest -q`：13项通过。
- `python -m py_compile Gemini\submit_batch_job.py`：通过。
- `python Gemini\submit_batch_job.py --help`：新参数可用。
- `python -m json.tool Batch_Launcher.ipynb`：Notebook JSON有效。
