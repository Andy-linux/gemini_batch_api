# Gallery First2 R2 恢复数据记录

## 已完成

- 16个GCS结果对象已流式下载到：
  `Gemini/output/watermark_detect/gallery_first2_r2_20260716_recovery/successful`
- 过滤后可解析的成功结果已整理到：
  `Gemini/output/watermark_detect/gallery_first2_r2_20260716_recovery_v2/successful`
- 从原始请求与可解析成功结果的 `custom_id` 差集生成恢复输入：
  `Gemini/jsonl/watermark_detect/gallery_first2_r2_20260716_recovery_v2`

## 对账

- 原始请求：3,126,259
- 原始GCS结果行：3,126,259
- 可解析成功结果：1,698,134
- 无候选回答/需恢复：1,428,125
- 恢复文件：29个，每批最多50,000行

只有包含 `response.candidates` 的结果进入成功输出；仅有
`promptFeedback.PROHIBITED_CONTENT` 的19,166行已纳入恢复输入。
