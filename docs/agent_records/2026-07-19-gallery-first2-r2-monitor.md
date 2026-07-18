# Gallery First2 R2 监控记录

## 监控环境

- 项目：`kokorolab`
- 位置：`global`
- 模型：`gemini-3.1-flash-lite`
- 监控任务：16个（RUN_ID `gallery_first2_r2_20260716`）
- 监控脚本在Windows默认GBK控制台会因emoji输出触发 `UnicodeEncodeError`；设置 `PYTHONIOENCODING=utf-8` 后监控正常运行。

## 最终状态

16个任务均为 `JOB_STATE_FAILED`，统一错误为：

> Deadline exceeded due to job running for maximum allowed duration of 24 hours. Please retry the unprocessed rows or start over with a smaller batch size.

统计总计：

- 总行数：3,126,259
- 成功：1,716,904
- 单行失败：94
- 未处理：1,409,261

这说明上传、模型解析和任务创建均已成功；失败发生在批处理运行超过24小时上限之后。
