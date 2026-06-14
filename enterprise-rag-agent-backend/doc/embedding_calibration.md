# Embedding 原型与阈值校准（ind-8）

## 配置

- **原型句**：`data/embedding_prototypes.yaml` — 每意图多条独立句子，相似度取 **max**
- **阈值**：同文件 `thresholds` 段（`sim_threshold`、`sim_margin`、`leave_submit_min_score`）
- **加载**：`services/intent/embedding_config.py`
- **推理**：`services/intent/embedding_fallback.py`（中置信度 `resolve_with_embedding`）

## 校准流程

需 BGE 服务（`Config.BGE_URL`，默认 8002）在线：

```bash
cd enterprise-rag-agent-backend
python calibrate_embedding.py --tiers core,smoke
python calibrate_embedding.py --tiers core --write   # 写回 YAML 阈值
```

产出：

- `reports/embedding_calibration.json` — 完整网格与逐条结果
- `reports/embedding_calibration.md` — 人类可读摘要

在黄金集 **confidence_level: medium** 子集上网格搜索 `sim_threshold` × `sim_margin`，最大化 `route_intent` 命中率。

## 维护原则

1. **扩原型**：在 YAML 增加代表性短句，避免只改 Python 里拼接长串
2. **调阈值**：优先跑 `calibrate_embedding.py --write`，少手改 `embedding_fallback.py`
3. **回归**：`pytest tests/test_embedding_config.py test_embedding_prototypes.py`
