# 结构化意图日志（ind-9）

每条 `POST /ask` 生成一条可追踪的意图裁决记录，核心字段 **`resolved_by`**（与黄金集 / `evaluate_intent` 一致）。

## 输出渠道

| 渠道 | 说明 |
|------|------|
| **stderr** | `INTENT_TRACE {json}` 单行（默认开启，`INTENT_TRACE_STDOUT=false` 关闭） |
| **JSONL 文件** | 设置 `INTENT_TRACE_JSONL=logs/intent_trace.jsonl` 追加写入 |
| **SSE** | `metadata.intent`：`trace_id`、`resolved_by`、`route_intent` 等 |
| **GET /state/{session_id}** | 响应字段 `intent_trace`：该会话最近一条完整记录 |

## 记录字段

```json
{
  "trace_id": "uuid",
  "session_id": "...",
  "query": "用户原问",
  "resolved_by": "embedding_agree:与规则一致(query_salary)",
  "resolved_bucket": "embedding",
  "query_type": "tool_query",
  "route_intent": "query_salary",
  "confidence_level": "medium",
  "stages": [
    {"stage": "request_start", "at": "..."},
    {"stage": "intent_classifier", "resolved_by": "...", ...},
    {"stage": "planner", ...},
    {"stage": "request_end", "at": "..."}
  ]
}
```

## 代码入口

- `services/intent_trace.py` — 构建、落盘、查询
- `LangGraphApp.stream` — `begin_intent_trace` / `finish_intent_trace`
- `intent_classifier_node` — `record_classifier_resolution`
- `classify_intent` — DM 短路时 `trace_stage("dm_pre_classify", ...)`

## 排查示例

```bash
# 从日志过滤
grep INTENT_TRACE logs/app.log | jq .

# 按 trace_id 查会话状态
curl http://127.0.0.1:9000/state/{session_id}
```
