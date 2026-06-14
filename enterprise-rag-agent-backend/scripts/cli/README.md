# CLI 工具（Phase 4）

正式实现位于本目录；仓库根目录保留同名 **兼容 shim**（`python evaluate_intent.py` 仍可用）。

| 脚本 | 说明 |
|------|------|
| `ingest.py` | 全量重建向量库（`enterprise/`） |
| `ingest_incremental.py` | 增量入库 |
| `evaluate_intent.py` | 意图黄金集评估 |
| `calibrate_embedding.py` | Embedding 阈值校准 |

```powershell
python scripts/cli/ingest.py
python scripts/cli/evaluate_intent.py --tiers smoke,core --offline
```

运维回归见 `scripts/ops/phase4_verify.py`。
