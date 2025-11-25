"""
意图识别完整演示程序
包含训练、测试和交互式对话
"""

import sys
from pathlib import Path
from ml_recognizer import MLIntentionRecognizer, create_sample_dataset


def demo_train_model():
    """演示：训练模型"""
    print("\n" + "="*60)
    print("📚 演示 1: 训练意图识别模型")
    print("="*60)
    
    # 准备训练数据
    print("\n1️⃣  准备训练数据...")
    texts, labels = create_sample_dataset()
    
    print(f"   训练样本数: {len(texts)}")
    print(f"   意图类别: {set(labels)}")
    
    # 显示部分样本
    print("\n   📝 部分训练样本:")
    for i in range(0, min(6, len(texts)), 1):
        print(f"      \"{texts[i]}\" -> {labels[i]}")
    
    # 创建并训练模型
    print("\n2️⃣  创建并训练模型...")
    recognizer = MLIntentionRecognizer(model_type="naive_bayes")
    results = recognizer.train(texts, labels, verbose=True)
    
    return recognizer


def demo_prediction(recognizer: MLIntentionRecognizer):
    """演示：预测意图"""
    print("\n" + "="*60)
    print("🎯 演示 2: 意图预测")
    print("="*60)
    
    test_cases = [
        "你好啊朋友",
        "我想查一下我的订单状态",
        "这个功能怎么用啊",
        "你们的服务态度太差了",
        "谢谢你的帮助",
        "我要走了再见",
        "今天天气真不错",  # 未训练的意图
    ]
    
    print("\n测试样本预测结果:\n")
    
    for text in test_cases:
        intent, confidence = recognizer.predict(text)
        
        # 获取所有意图的得分
        all_scores = recognizer.predict_with_all_scores(text)
        top_3 = list(all_scores.items())[:3]
        
        print(f"📝 输入: \"{text}\"")
        print(f"   ✅ 预测意图: {intent}")
        print(f"   📊 置信度: {confidence:.2%}")
        print(f"   🏆 Top 3 得分:")
        for i, (intent_name, score) in enumerate(top_3, 1):
            bar = "█" * int(score * 20)
            print(f"      {i}. {intent_name:6s} {score:.2%} {bar}")
        print()


def demo_model_comparison():
    """演示：比较不同模型"""
    print("\n" + "="*60)
    print("⚖️  演示 3: 模型对比")
    print("="*60)
    
    texts, labels = create_sample_dataset()
    
    models = ["naive_bayes", "svm"]
    results = {}
    
    for model_type in models:
        print(f"\n训练 {model_type.upper()} 模型:")
        print("-" * 40)
        
        recognizer = MLIntentionRecognizer(model_type=model_type)
        result = recognizer.train(texts, labels, verbose=False)
        results[model_type] = result
        
        print(f"✅ {model_type.upper()}: 准确率 = {result['accuracy']:.2%}")
    
    print("\n" + "="*60)
    print("📊 模型对比总结:")
    print("="*60)
    for model_type, result in results.items():
        print(f"{model_type.upper():15s}: {result['accuracy']:.2%}")
    
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\n🏆 最佳模型: {best_model[0].upper()} ({best_model[1]['accuracy']:.2%})")


def demo_save_load_model():
    """演示：保存和加载模型"""
    print("\n" + "="*60)
    print("💾 演示 4: 模型保存与加载")
    print("="*60)
    
    # 训练并保存模型
    print("\n1️⃣  训练新模型...")
    texts, labels = create_sample_dataset()
    recognizer = MLIntentionRecognizer(model_type="naive_bayes")
    recognizer.train(texts, labels, verbose=False)
    
    # 保存模型
    model_path = Path("models/intent_model.pkl")
    print(f"\n2️⃣  保存模型到 {model_path}...")
    recognizer.save_model(model_path)
    
    # 加载模型
    print(f"\n3️⃣  从文件加载模型...")
    new_recognizer = MLIntentionRecognizer()
    new_recognizer.load_model(model_path)
    
    # 测试加载的模型
    print(f"\n4️⃣  测试加载的模型...")
    test_text = "你好世界"
    intent, confidence = new_recognizer.predict(test_text)
    print(f"   输入: \"{test_text}\"")
    print(f"   预测: {intent} (置信度: {confidence:.2%})")
    print(f"\n✅ 模型保存和加载成功！")
    
    return model_path


def demo_interactive(recognizer: MLIntentionRecognizer):
    """演示：交互式对话"""
    print("\n" + "="*60)
    print("💬 演示 5: 交互式意图识别")
    print("="*60)
    print("\n提示:")
    print("  - 输入任意文本，系统会识别你的意图")
    print("  - 输入 'quit' 或 'exit' 退出")
    print("  - 输入 'info' 查看模型信息")
    print("\n" + "-"*60)
    
    # 意图响应模板
    responses = {
        "问候": "你好！很高兴见到你！有什么可以帮助你的吗？",
        "查询": "好的，我可以帮你查询。请告诉我你想查询什么内容？",
        "帮助": "我来帮你！请告诉我你遇到什么问题了？",
        "投诉": "非常抱歉给你带来不好的体验。我会记录你的反馈并转给相关部门处理。",
        "感谢": "不客气！很高兴能帮到你！",
        "退出": "再见！期待下次与你交流！",
    }
    
    while True:
        try:
            user_input = input("\n👤 你: ").strip()
            
            if not user_input:
                continue
            
            # 特殊命令
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("🤖 AI: 再见！")
                break
            
            if user_input.lower() == 'info':
                info = recognizer.get_model_info()
                print(f"🤖 AI: 模型信息:")
                print(f"    - 模型类型: {info['model_type']}")
                print(f"    - 支持意图: {', '.join(info['intents'])}")
                continue
            
            # 预测意图
            intent, confidence = recognizer.predict(user_input)
            
            # 获取响应
            response = responses.get(intent, "我理解了你的意思，但暂时不知道如何回应。")
            
            # 显示结果
            print(f"🤖 AI: {response}")
            print(f"    [识别意图: {intent}, 置信度: {confidence:.2%}]")
            
        except KeyboardInterrupt:
            print("\n\n🤖 AI: 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {str(e)}")


def main():
    """主函数"""
    print("\n" + "="*60)
    print("🚀 机器学习意图识别系统 - 完整演示")
    print("="*60)
    print("\n这是一个使用 scikit-learn 构建的意图识别系统")
    print("适合初学者学习机器学习和自然语言处理\n")
    
    # 演示 1: 训练模型
    recognizer = demo_train_model()
    
    # 演示 2: 预测意图
    demo_prediction(recognizer)
    
    # 演示 3: 模型对比
    demo_model_comparison()
    
    # 演示 4: 保存和加载模型
    model_path = demo_save_load_model()
    
    # 演示 5: 交互式对话
    print("\n是否进入交互式对话模式？(y/n): ", end="")
    try:
        choice = input().strip().lower()
        if choice in ['y', 'yes', '是']:
            demo_interactive(recognizer)
    except:
        pass
    
    print("\n" + "="*60)
    print("✅ 所有演示完成！")
    print("="*60)
    print(f"\n💡 提示:")
    print(f"  - 训练好的模型已保存到: {model_path}")
    print(f"  - 你可以查看 ml_recognizer.py 了解实现细节")
    print(f"  - 尝试添加更多训练数据来提高准确率")
    print(f"  - 可以尝试不同的模型类型 (naive_bayes, svm)")
    print("\n")


if __name__ == "__main__":
    main()

