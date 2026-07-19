# Gallery 裁切输入三组拆分与 Gemini 第三批恢复记录

日期：2026-07-20

## 结论

- 已核对 `D:\workspace\cut-codex-r2-audit` 当前
  `codex/gallery-r2-audit` 分支。核对时本地与远端均为
  `80928865314b2508c44d33112a924b9edc78c9aa`；部署记录中的
  `570cdf34e66794e419fc1141c1753b8f09d06aac` 是其祖先，两者之间
  `post_crop_pipeline.py` 没有变化。
- 生成的 `watermark_detection.csv` 与 `post_metadata.parquet` 满足当前
  `post_crop_pipeline.py` 的字段和数据约束。
- 本批权威图片清单包含 1,563,150 个 post、27,604,889 张图片，不是约
  1,500 万个 post。Gemini 只标注每个 post 的 0/1 样本，所以提交结果为
  3,126,259 行。
- 当前部署只支持固定来源
  `https://data.example-media.test/{post_id}/{image_index}.webp`。
  因此完整三组输入与可由当前部署安全直跑的 `current_deployment` 子集
  分开输出，未把其他域名或非标准路径伪装成可直接运行。

## Gemini 两轮结果与第三批恢复

- 合并结果：3,126,259 行
- 严格解析成功：3,091,387 行
- prompt feedback：34,712 行
- API 失败：158 行
- 任务解析失败：2 行
- 第三批恢复：34,872 行，1 个 JSONL
- 共享同一实际 URL 的缺失 0/1 身份安全补齐：40 行；另一个缺失身份的
  来源检测没有成功，因此对应 post 仍被隔离，没有伪造结果。

第三批恢复文件：

`Gemini/jsonl/watermark_detect/gallery_first2_r2_20260716_recovery_v3/WatermarkDetectTask_recovery_batch_001.jsonl`

## 三组 post

| 组 | 原始分组 post | 检测/索引完整 post | 当前部署可直跑 post | 需要来源路由 |
|---|---:|---:|---:|---:|
| 第一组：第一批结果交集 | 715,293 | 702,847 | 629,505 | 73,342 |
| 第二组：多语言 media 减第一组 | 320,688 | 319,936 | 319,864 | 72 |
| 第三组：剩余 | 527,169 | 509,917 | 439,002 | 70,915 |
| 合计 | 1,563,150 | 1,532,700 | 1,388,371 | 144,329 |

用户指定的 `1media_items_t2i.jsonl` 实际扫描到 6,239,914 行、无缺失
`post_id` 行；其中 591,843 个唯一 post 与 Gemini post 全集相交。第二组
按优先级减去第一组后为 320,688 个原始 post。

隔离清单：

- 非 0 起连续索引：270 个 post
- 检测不完整：30,197 个 post
- 检测和索引完整、但当前固定来源不兼容：144,329 个 post

非连续与检测不完整条件存在 17 个重叠 post，因此不能把两个隔离数直接
相加推导有效总数。

## 输出位置

根目录：

`Gemini/output/watermark_detect/gallery_first2_r2_20260716_cut_inputs_20260720`

每个拆分目录包含：

- `watermark_detection.csv`
- `post_metadata.parquet`
- `post_ids.txt`
- `source_routes.parquet`
- `current_deployment/watermark_detection.csv`
- `current_deployment/post_metadata.parquet`
- `current_deployment/post_ids.txt`

另外包含 `manifest.json`、`post_profile.parquet`、
`routing_required_post_ids.txt`、`noncontiguous_post_ids.txt`、
`incomplete_detection_post_ids.txt` 和 `failed_result_details.jsonl`。

## 独立验证

- 三组有效 post 合计 1,532,700，且去重后仍为 1,532,700。
- 当前部署安全子集合计 1,388,371；直接对 27,604,889 行源图片清单重新
  检查，进入该子集的图片 URL 不兼容数为 0。
- metadata 的 `downloaded_count` 与权威图片清单逐 post 不一致数为 0。
- 六份检测 CSV（完整三组及三个当前部署子集）的 custom_id 重复、非法
  布尔值、非法 JSON、bbox 数量/坐标错误、检测与 post 名单不一致均为 0。
- 第三批恢复 custom_id 重复数为 0，与已解析成功集合重叠数为 0，并与
  `failed_result_details.jsonl` 集合完全一致。
- `python -m pytest -q`：24 passed。
