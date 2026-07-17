# 输入数据目录

本目录中的大型 CSV 仅保存在本机，不进入普通 Git 对象；映射配置和生成清单会进入 Git。

## gallery first2 R2 交付快照

- 原始文件：`D:\workspace\2.5数据收集\gallery二次探索\out\gallery_first2_r2_delivery_snapshot_20260716\first2_r2_delivery_snapshot.csv`
- 映射配置：`gallery_first2_r2_delivery_snapshot_20260716.mapping.json`
- 规范化输入：`gallery_first2_r2_delivery_snapshot_20260716_mapped.csv`
- 生成清单：`gallery_first2_r2_delivery_snapshot_20260716_mapped.manifest.json`

生成命令：

```powershell
python Gemini/prepare_mapped_input.py `
  --input "D:\workspace\2.5数据收集\gallery二次探索\out\gallery_first2_r2_delivery_snapshot_20260716\first2_r2_delivery_snapshot.csv" `
  --output "input\gallery_first2_r2_delivery_snapshot_20260716_mapped.csv" `
  --mapping "input\gallery_first2_r2_delivery_snapshot_20260716.mapping.json" `
  --manifest "input\gallery_first2_r2_delivery_snapshot_20260716_mapped.manifest.json"
```

准备脚本默认拒绝覆盖已有规范化输入。确实需要重建时，先保留旧文件，或显式传入 `--overwrite`。
