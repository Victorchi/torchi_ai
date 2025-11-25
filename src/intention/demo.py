"""
Intention Demo
意图识别演示程序
"""

from typing import Dict, List, Optional
import json


class IntentionRecognizer:
    """意图识别器"""
    
    def __init__(self):
        """初始化意图识别器"""
        self.intents = {
            "问候": ["你好", "嗨", "早上好", "晚上好", "您好"],
            "查询": ["查询", "查找", "搜索", "找", "请问"],
            "帮助": ["帮助", "怎么", "如何", "帮我"],
            "退出": ["退出", "再见", "拜拜", "结束"],
        }
    
    def recognize(self, text: str) -> Optional[str]:
        """
        识别文本的意图
        
        Args:
            text: 输入文本
            
        Returns:
            识别到的意图，如果没有匹配则返回 None
        """
        text = text.lower().strip()
        
        for intent, keywords in self.intents.items():
            for keyword in keywords:
                if keyword in text:
                    return intent
        
        return None
    
    def get_response(self, intent: str) -> str:
        """
        根据意图获取响应
        
        Args:
            intent: 识别到的意图
            
        Returns:
            响应文本
        """
        responses = {
            "问候": "你好！很高兴为您服务！",
            "查询": "请告诉我您想查询什么内容？",
            "帮助": "我可以帮助您识别意图。请输入您的问题。",
            "退出": "再见！期待下次与您交流！",
        }
        
        return responses.get(intent, "抱歉，我还不理解这个意图。")
    
    def add_intent(self, intent: str, keywords: List[str]):
        """
        添加新的意图
        
        Args:
            intent: 意图名称
            keywords: 关键词列表
        """
        if intent in self.intents:
            self.intents[intent].extend(keywords)
        else:
            self.intents[intent] = keywords
    
    def get_intents_info(self) -> Dict:
        """
        获取所有意图信息
        
        Returns:
            意图信息字典
        """
        return {
            "总数": len(self.intents),
            "意图列表": list(self.intents.keys()),
            "详细信息": self.intents
        }


def demo_basic():
    """基础演示"""
    print("="*50)
    print("意图识别基础演示")
    print("="*50)
    
    recognizer = IntentionRecognizer()
    
    test_cases = [
        "你好",
        "我想查询一下订单",
        "请帮助我",
        "我要退出",
        "今天天气怎么样",
    ]
    
    for text in test_cases:
        intent = recognizer.recognize(text)
        response = recognizer.get_response(intent) if intent else "未识别到意图"
        
        print(f"\n输入: {text}")
        print(f"意图: {intent}")
        print(f"响应: {response}")


def demo_interactive():
    """交互式演示"""
    print("\n" + "="*50)
    print("意图识别交互式演示")
    print("="*50)
    print("提示: 输入 'quit' 退出程序\n")
    
    recognizer = IntentionRecognizer()
    
    # 显示可用的意图
    intents_info = recognizer.get_intents_info()
    print(f"当前支持 {intents_info['总数']} 种意图:")
    for i, intent in enumerate(intents_info['意图列表'], 1):
        print(f"  {i}. {intent}: {', '.join(intents_info['详细信息'][intent])}")
    
    print("\n开始对话:")
    print("-"*50)
    
    while True:
        try:
            user_input = input("\n您: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("AI: 再见！")
                break
            
            intent = recognizer.recognize(user_input)
            response = recognizer.get_response(intent) if intent else "抱歉，我还不太理解您的意思。"
            
            print(f"AI: {response}")
            
            if intent == "退出":
                break
                
        except KeyboardInterrupt:
            print("\n\nAI: 再见！")
            break
        except Exception as e:
            print(f"\n错误: {str(e)}")


def demo_advanced():
    """高级演示 - 动态添加意图"""
    print("\n" + "="*50)
    print("意图识别高级演示 - 动态添加意图")
    print("="*50)
    
    recognizer = IntentionRecognizer()
    
    # 添加新的意图
    print("\n添加新意图: 天气查询")
    recognizer.add_intent("天气查询", ["天气", "气温", "下雨", "晴天"])
    
    # 显示更新后的意图信息
    intents_info = recognizer.get_intents_info()
    print(f"\n更新后的意图信息:")
    print(json.dumps(intents_info, ensure_ascii=False, indent=2))
    
    # 测试新添加的意图
    test_text = "今天天气怎么样"
    intent = recognizer.recognize(test_text)
    print(f"\n测试文本: {test_text}")
    print(f"识别意图: {intent}")


def main():
    """主函数"""
    print("\n🚀 Intention Recognition Demo 启动")
    print("意图识别演示程序\n")
    
    # 运行基础演示
    demo_basic()
    
    # 运行高级演示
    demo_advanced()
    
    # 运行交互式演示
    demo_interactive()
    
    print("\n✅ 演示完成！")


if __name__ == "__main__":
    main()

