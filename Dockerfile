# 使用 Python 官方镜像作为基础镜像
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装 uv 包管理器
RUN pip install --no-cache-dir uv

# 复制 requirements.txt
COPY requirements.txt .

# 使用 uv 安装依赖
RUN uv pip install --system -r requirements.txt

# 复制项目文件
COPY . .

# 设置环境变量
ENV PYTHONUNBUFFERED=1

# 暴露端口（根据需要调整）
EXPOSE 8000

# 运行主程序
CMD ["python", "main.py"]

