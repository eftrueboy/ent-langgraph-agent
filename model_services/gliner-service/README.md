# 快速构建镜像的命令
docker compose build --progress=plain --no-cache gliner

# 启动服务
docker compose up -d gliner

# 查看日志
docker logs -f gliner-service

# 停掉旧容器
docker compose down

# 重新构建镜像（建议使用 --no-cache 确保环境变量生效）：
docker compose build --no-cache

# 重新构建 + 启动
docker compose up -d


# 查看所有docker容器，包括已经退出的
docker ps -a | grep gliner-service

# 删除已退出的容器
docker rm gliner-service


# 随docker服务自启
docker run -d --name gliner-service --restart unless-stopped -p 8005:8005 gliner-service-gliner:latest


# 查看模型版本
docker exec -it gliner-service bash

ls /root/.cache/huggingface/hub





# 彻底干净重来
docker compose down
docker rmi gliner-service-gliner
docker compose up -d --build

