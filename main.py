#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Torchi AI 主程序 - 意图识别系统
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def show_menu():
    """显示主菜单"""
    print("\n" + "="*60)
    print("🤖 Torchi AI - 意图识别系统")
    print("="*60)
    print("\n请选择运行模式:\n")
    print("  1. 简单演示 - 基于关键词匹配")
    print("  2. 机器学习演示 - 基于 sklearn (推荐)")
    print("  3. 完整训练和测试流程")
    print("  0. 退出")
    print("\n" + "-"*60)


def main():
    """主函数"""
    print(f"Python 版本: {sys.version.split()[0]}\n")
    
    while True:
        show_menu()
        
        try:
            choice = input("\n请输入选项 (0-3): ").strip()
            
            if choice == "0":
                print("\n👋 再见！")
                break
            
            elif choice == "1":
                print("\n启动简单演示模式...")
                from src.intention.demo import main as demo_main
                demo_main()
                input("\n按回车键返回主菜单...")
            
            elif choice == "2":
                print("\n启动机器学习演示模式...")
                from src.intention.ml_recognizer import MLIntentionRecognizer, create_sample_dataset
                
                # 快速演示
                print("\n📚 准备训练数据...")
                texts, labels = create_sample_dataset()
                
                print("🚀 训练模型...")
                recognizer = MLIntentionRecognizer(model_type="naive_bayes")
                recognizer.train(texts, labels, verbose=True)
                
                print("\n🧪 测试预测:")
                test_cases = [
                    "你好呀",
                    "我想查询订单",
                    "怎么使用",
                    "服务不好要投诉",
                    "谢谢帮忙",
                ]
                
                for text in test_cases:
                    intent, confidence = recognizer.predict(text)
                    print(f"  输入: \"{text}\" -> {intent} ({confidence:.2%})")
                
                input("\n按回车键返回主菜单...")
            
            elif choice == "3":
                print("\n启动完整演示模式...")
                from src.intention.train_and_demo import main as full_demo_main
                full_demo_main()
                input("\n按回车键返回主菜单...")
            
            else:
                print("❌ 无效选项，请重新选择")
        
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 错误: {str(e)}")
            import traceback
            traceback.print_exc()
            input("\n按回车键返回主菜单...")


if __name__ == "__main__":
    main()

