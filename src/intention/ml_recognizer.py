"""
基于机器学习的意图识别器
使用 sklearn 实现的意图分类系统
适合初学者学习
"""

from typing import List, Tuple, Optional, Dict
import pickle
from pathlib import Path
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import warnings

warnings.filterwarnings('ignore')


class MLIntentionRecognizer:
    """
    基于机器学习的意图识别器
    
    这个类使用 sklearn 实现意图分类，包括：
    - TF-IDF 特征提取
    - 多种分类算法（朴素贝叶斯、SVM）
    - 模型训练和评估
    - 模型保存和加载
    """
    
    def __init__(self, model_type: str = "naive_bayes"):
        """
        初始化意图识别器
        
        参数:
            model_type: 模型类型，可选 "naive_bayes" 或 "svm"
        """
        self.model_type = model_type
        self.pipeline = None
        self.label_names = None
        self.is_trained = False
        
        # 创建机器学习管道
        self._build_pipeline()
    
    def _build_pipeline(self):
        """构建机器学习管道"""
        # TF-IDF 向量化器（将文本转换为数字特征）
        vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize,  # 使用中文分词
            max_features=1000,  # 最多使用 1000 个特征词
            ngram_range=(1, 2),  # 使用单词和词组
            min_df=1,  # 词语至少出现 1 次
        )
        
        # 选择分类器
        if self.model_type == "naive_bayes":
            # 朴素贝叶斯分类器（适合文本分类，速度快）
            classifier = MultinomialNB(alpha=0.1)
        elif self.model_type == "svm":
            # 支持向量机（准确率通常更高）
            classifier = SVC(kernel='linear', C=1.0, probability=True)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
        
        # 创建管道：先向量化，再分类
        self.pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('classifier', classifier)
        ])
    
    def _tokenize(self, text: str) -> List[str]:
        """
        中文分词
        
        参数:
            text: 输入文本
            
        返回:
            分词后的词语列表
        """
        # 使用 jieba 进行中文分词
        words = jieba.lcut(text.lower().strip())
        # 过滤掉单字符（通常是标点符号）
        return [w for w in words if len(w) > 1]
    
    def train(
        self,
        texts: List[str],
        labels: List[str],
        test_size: float = 0.2,
        verbose: bool = True
    ) -> Dict:
        """
        训练模型
        
        参数:
            texts: 训练文本列表
            labels: 对应的意图标签列表
            test_size: 测试集比例（默认 20%）
            verbose: 是否显示训练信息
            
        返回:
            训练结果字典
        """
        if len(texts) != len(labels):
            raise ValueError("文本和标签数量不匹配")
        
        if len(texts) < 10:
            print("⚠️  警告：训练数据较少，建议至少准备 50 条数据以获得更好效果")
        
        # 保存标签名称
        self.label_names = list(set(labels))
        
        # 分割训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels,
            test_size=test_size,
            random_state=42,
            stratify=labels  # 保持标签比例
        )
        
        if verbose:
            print(f"📊 数据集信息:")
            print(f"  - 训练集大小: {len(X_train)}")
            print(f"  - 测试集大小: {len(X_test)}")
            print(f"  - 意图类别数: {len(self.label_names)}")
            print(f"  - 意图列表: {', '.join(self.label_names)}")
            print(f"\n🚀 开始训练 {self.model_type} 模型...")
        
        # 训练模型
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True
        
        # 评估模型
        y_pred = self.pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # 交叉验证
        if len(texts) >= 10:  # 数据足够才做交叉验证
            cv_scores = cross_val_score(
                self.pipeline, texts, labels, cv=min(5, len(texts) // 2)
            )
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
        else:
            cv_mean, cv_std = None, None
        
        if verbose:
            print(f"✅ 训练完成！")
            print(f"\n📈 模型评估:")
            print(f"  - 测试集准确率: {accuracy:.2%}")
            if cv_mean is not None:
                print(f"  - 交叉验证准确率: {cv_mean:.2%} (±{cv_std:.2%})")
            print(f"\n📋 详细分类报告:")
            print(classification_report(y_test, y_pred, zero_division=0))
        
        return {
            "accuracy": accuracy,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "n_intents": len(self.label_names)
        }
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        预测单个文本的意图
        
        参数:
            text: 输入文本
            
        返回:
            (预测的意图, 置信度)
        """
        if not self.is_trained:
            raise RuntimeError("模型还未训练，请先调用 train() 方法")
        
        # 预测
        intent = self.pipeline.predict([text])[0]
        
        # 获取概率（置信度）
        probabilities = self.pipeline.predict_proba([text])[0]
        confidence = max(probabilities)
        
        return intent, confidence
    
    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """
        批量预测
        
        参数:
            texts: 文本列表
            
        返回:
            [(意图, 置信度)] 列表
        """
        if not self.is_trained:
            raise RuntimeError("模型还未训练，请先调用 train() 方法")
        
        intents = self.pipeline.predict(texts)
        probabilities = self.pipeline.predict_proba(texts)
        confidences = [max(probs) for probs in probabilities]
        
        return list(zip(intents, confidences))
    
    def predict_with_all_scores(self, text: str) -> Dict[str, float]:
        """
        预测并返回所有意图的得分
        
        参数:
            text: 输入文本
            
        返回:
            {意图: 概率} 字典
        """
        if not self.is_trained:
            raise RuntimeError("模型还未训练，请先调用 train() 方法")
        
        probabilities = self.pipeline.predict_proba([text])[0]
        intent_scores = dict(zip(self.pipeline.classes_, probabilities))
        
        # 按概率排序
        return dict(sorted(intent_scores.items(), key=lambda x: x[1], reverse=True))
    
    def save_model(self, filepath: str):
        """
        保存模型到文件
        
        参数:
            filepath: 保存路径
        """
        if not self.is_trained:
            raise RuntimeError("模型还未训练，无法保存")
        
        model_data = {
            'pipeline': self.pipeline,
            'model_type': self.model_type,
            'label_names': self.label_names
        }
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✅ 模型已保存到: {filepath}")
    
    def load_model(self, filepath: str):
        """
        从文件加载模型
        
        参数:
            filepath: 模型文件路径
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.pipeline = model_data['pipeline']
        self.model_type = model_data['model_type']
        self.label_names = model_data['label_names']
        self.is_trained = True
        
        print(f"✅ 模型已加载: {filepath}")
        print(f"  - 模型类型: {self.model_type}")
        print(f"  - 支持意图: {', '.join(self.label_names)}")
    
    def get_model_info(self) -> Dict:
        """
        获取模型信息
        
        返回:
            模型信息字典
        """
        return {
            "model_type": self.model_type,
            "is_trained": self.is_trained,
            "n_intents": len(self.label_names) if self.label_names else 0,
            "intents": self.label_names
        }


def create_sample_dataset() -> Tuple[List[str], List[str]]:
    """
    创建示例训练数据集
    
    返回:
        (文本列表, 标签列表)
    """
    # 问候意图
    greetings = [
        "你好", "您好", "嗨", "hi", "hello",
        "早上好", "晚上好", "下午好",
        "很高兴见到你", "你好呀",
        "打个招呼", "问候一下",
    ]
    
    # 查询意图
    queries = [
        "查询订单", "查找信息", "搜索内容",
        "我想查一下", "帮我找找", "请问在哪里",
        "怎么查询", "如何搜索", "在哪能找到",
        "订单状态", "物流信息", "账户余额",
    ]
    
    # 帮助意图
    helps = [
        "帮助", "帮我", "需要帮助",
        "怎么用", "如何使用", "怎么操作",
        "不会用", "教教我", "能帮忙吗",
        "有什么功能", "使用说明", "操作指南",
    ]
    
    # 投诉意图
    complaints = [
        "投诉", "不满意", "太差了",
        "这是什么服务", "要投诉", "体验很差",
        "质量太差", "很失望", "不行",
        "问题很多", "有意见", "不好用",
    ]
    
    # 感谢意图
    thanks = [
        "谢谢", "感谢", "多谢",
        "太感谢了", "非常感谢", "谢谢你",
        "帮了大忙", "太好了谢谢", "thanks",
    ]
    
    # 退出意图
    exits = [
        "退出", "再见", "拜拜",
        "结束", "不聊了", "bye",
        "下次见", "先走了", "886",
    ]
    
    # 组合数据
    texts = greetings + queries + helps + complaints + thanks + exits
    labels = (
        ["问候"] * len(greetings) +
        ["查询"] * len(queries) +
        ["帮助"] * len(helps) +
        ["投诉"] * len(complaints) +
        ["感谢"] * len(thanks) +
        ["退出"] * len(exits)
    )
    
    return texts, labels


if __name__ == "__main__":
    print("🤖 机器学习意图识别器测试\n")
    
    # 创建训练数据
    print("📝 准备训练数据...")
    texts, labels = create_sample_dataset()
    print(f"总共 {len(texts)} 条训练数据\n")
    
    # 创建并训练模型
    recognizer = MLIntentionRecognizer(model_type="naive_bayes")
    recognizer.train(texts, labels)
    
    # 测试预测
    print("\n" + "="*50)
    print("🧪 测试预测")
    print("="*50)
    
    test_cases = [
        "你好呀",
        "我要查询订单信息",
        "怎么使用这个功能",
        "服务太差了我要投诉",
        "非常感谢你的帮助",
        "再见拜拜",
    ]
    
    for text in test_cases:
        intent, confidence = recognizer.predict(text)
        print(f"\n输入: {text}")
        print(f"意图: {intent} (置信度: {confidence:.2%})")
        
        # 显示所有意图的得分
        all_scores = recognizer.predict_with_all_scores(text)
        print(f"所有得分: {', '.join([f'{k}: {v:.2%}' for k, v in list(all_scores.items())[:3]])}")

