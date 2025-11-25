"""
Intention 模块
用于演示意图识别和处理

包含两种实现方式:
1. demo.py - 基于关键词匹配的简单意图识别
2. ml_recognizer.py - 基于机器学习(sklearn)的意图识别
"""

__version__ = "0.1.0"

from .demo import IntentionRecognizer
from .ml_recognizer import MLIntentionRecognizer, create_sample_dataset

__all__ = [
    'IntentionRecognizer',
    'MLIntentionRecognizer',
    'create_sample_dataset'
]

