# Torchi AI 项目文档

## 项目结构

```
torchi_ai/
├── .venv/              # 虚拟环境（使用 uv 管理）
├── .vscode/            # VSCode 配置
│   ├── launch.json     # 调试配置
│   └── settings.json   # 编辑器设置
├── doc/                # 项目文档
├── src/                # 源代码
│   ├── __init__.py
│   └── intention/      # 意图识别模块
│       ├── __init__.py
│       └── demo.py     # 意图识别演示
├── Dockerfile          # Docker 配置
├── .dockerignore       # Docker 忽略文件
├── main.py             # 主程序入口
├── requirements.txt    # 项目依赖
└── README.md           # 项目说明
```

## 快速开始

### 1. 环境设置

项目使用 `uv` 管理虚拟环境：

```bash
# 激活虚拟环境
source .venv/bin/activate

# 安装依赖
uv pip install -r requirements.txt
```

### 2. 运行项目

#### 方式一：使用 VSCode 调试

在 VSCode 中，按 `F5` 或选择以下调试配置之一：

- **Python: 当前文件** - 运行当前打开的文件
- **Python: main.py** - 运行主程序
- **Python: Intention Demo** - 运行意图识别演示

#### 方式二：命令行运行

```bash
# 运行主程序
python main.py

# 运行意图识别演示
python src/intention/demo.py
```

### 3. Docker 部署

```bash
# 构建镜像
docker build -t torchi-ai .

# 运行容器
docker run -it torchi-ai
```

## 意图识别模块 (Intention)

### 功能说明

意图识别模块提供了基础的文本意图识别功能，包括：

- 🎯 **意图识别**: 从用户输入中识别意图
- 💬 **智能响应**: 根据识别的意图生成响应
- 🔧 **动态扩展**: 支持动态添加新的意图
- 🎮 **交互模式**: 提供交互式对话体验

### 使用示例

```python
from src.intention.demo import IntentionRecognizer

# 创建识别器
recognizer = IntentionRecognizer()

# 识别意图
text = "你好"
intent = recognizer.recognize(text)
response = recognizer.get_response(intent)

print(f"输入: {text}")
print(f"意图: {intent}")
print(f"响应: {response}")
```

### 运行演示

```bash
python src/intention/demo.py
```

演示程序包含三个部分：
1. **基础演示**: 展示基本的意图识别功能
2. **高级演示**: 演示如何动态添加新意图
3. **交互式演示**: 提供命令行对话界面

## 开发指南

### 添加新功能

1. 在 `src/` 目录下创建新的模块
2. 更新 `.vscode/launch.json` 添加调试配置
3. 更新 `requirements.txt` 添加新依赖
4. 更新文档说明新功能

### 代码规范

- 使用 Type Hints
- 添加文档字符串
- 遵循 PEP 8 编码规范

## 技术栈

- **Python**: 3.10+
- **包管理**: uv
- **开发工具**: VSCode
- **容器化**: Docker

## 许可证

请参考项目根目录下的 LICENSE 文件。

