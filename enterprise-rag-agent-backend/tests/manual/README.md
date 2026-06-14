# 手工 / 脚本回归

脚本式用例已迁入 ``tests/test_classifier_*.py``；本目录保留需手工连服务的脚本。

运行示例：

```powershell
$env:MEMORY_BACKEND = "memory"
python tests/manual/test_intent.py
python tests/manual/test_dependent_dag.py
```
