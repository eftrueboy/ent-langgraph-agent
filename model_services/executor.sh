# 语义执行器
docker run -d --gpus all --name Qwen3-14B-AWQ --restart unless-stopped -p 8000:8000 -v /mnt/g/models/Qwen3-14B-AWQ:/model vllm/vllm-openai:latest --model /model --served-model-name Qwen3-14B-AWQ --host 0.0.0.0 --port 8000 --quantization awq_marlin --gpu-memory-utilization 0.70 --max-model-len 8192 --max-num-seqs 4 --enable-prefix-caching --enforce-eager --disable-log-stats
