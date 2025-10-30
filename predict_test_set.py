#!/usr/bin/env python3
"""
预测测试集并生成提交文件
对test.json中的文本进行情感分析预测，生成submission.csv
"""

import os
import sys
import json
import pandas as pd
import argparse
import logging
from pathlib import Path

# 添加scripts目录到Python路径
scripts_path = os.path.join(os.path.dirname(__file__), 'scripts')
if scripts_path not in sys.path:
    sys.path.insert(0, scripts_path)

from evaluator import SentimentEvaluator

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def predict_test_set(test_json_path: str, model_path: str = None, 
                    output_path: str = None, batch_size: int = 32):
    """
    预测测试集并生成提交文件
    
    Args:
        test_json_path: 测试JSON文件路径
        model_path: 模型路径
        output_path: 输出CSV文件路径
        batch_size: 批次大小
    """
    
    # 设置默认路径
    if model_path is None:
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'best_model')
    if output_path is None:
        output_path = os.path.join(os.path.dirname(__file__), 'submission.csv')
    
    # 检查文件是否存在
    if not os.path.exists(test_json_path):
        logger.error(f"测试文件不存在: {test_json_path}")
        return None
    
    if not os.path.exists(model_path):
        logger.error(f"模型路径不存在: {model_path}")
        return None
    
    logger.info("=== 开始预测测试集 ===")
    logger.info(f"测试文件: {test_json_path}")
    logger.info(f"模型路径: {model_path}")
    logger.info(f"输出文件: {output_path}")
    
    try:
        # 1. 加载测试数据
        logger.info("加载测试数据...")
        with open(test_json_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        logger.info(f"测试数据条数: {len(test_data)}")
        
        # 2. 提取文本
        test_texts = [item['reviews'] for item in test_data]
        logger.info(f"提取到 {len(test_texts)} 条文本")
        
        # 3. 初始化评估器
        logger.info("初始化评估器...")
        evaluator = SentimentEvaluator(
            model_path=model_path,
            device='auto'  # 自动检测设备
        )
        
        # 4. 批量预测
        logger.info("开始预测...")
        predictions, confidences = evaluator.predict_batch(
            texts=test_texts,
            batch_size=batch_size
        )
        
        logger.info(f"预测完成，共 {len(predictions)} 条结果")
        
        # 5. 创建结果DataFrame
        results_df = pd.DataFrame({
            'reviews': test_texts,
            'sentiment': predictions
        })
        
        # 6. 保存结果
        logger.info(f"保存结果到: {output_path}")
        results_df.to_csv(output_path, index=False, encoding='utf-8')
        
        # 7. 统计结果
        sentiment_counts = results_df['sentiment'].value_counts()
        logger.info("=== 预测结果统计 ===")
        logger.info(f"负面情感 (0): {sentiment_counts.get(0, 0)} 条")
        logger.info(f"正面情感 (1): {sentiment_counts.get(1, 0)} 条")
        
        # 8. 显示一些示例结果
        logger.info("\n=== 预测示例 ===")
        for i in range(min(5, len(results_df))):
            text = results_df.iloc[i]['reviews']
            sentiment = results_df.iloc[i]['sentiment']
            confidence = confidences[i]
            sentiment_label = "正面" if sentiment == 1 else "负面"
            logger.info(f"示例 {i+1}:")
            logger.info(f"  文本: {text[:100]}...")
            logger.info(f"  预测: {sentiment_label} (置信度: {confidence:.4f})")
        
        logger.info("=== 预测完成 ===")
        return results_df
        
    except Exception as e:
        logger.error(f"预测过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='预测测试集并生成提交文件')
    parser.add_argument('--test-file', type=str, 
                       default='/home/xingpeng001/6483_miniproject/test.json',
                       help='测试JSON文件路径')
    parser.add_argument('--model-path', type=str, 
                       help='模型路径 (默认: ./models/best_model)')
    parser.add_argument('--output', type=str,
                       help='输出CSV文件路径 (默认: ./submission.csv)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='批次大小 (默认: 32)')
    parser.add_argument('--model-type', type=str, choices=['best', 'final'], 
                       default='best', help='选择使用的模型类型 (默认: best)')
    
    args = parser.parse_args()
    
    # 根据模型类型设置路径
    if args.model_path is None:
        model_type = args.model_type
        args.model_path = os.path.join(os.path.dirname(__file__), 'models', f'{model_type}_model')
    
    # 运行预测
    results = predict_test_set(
        test_json_path=args.test_file,
        model_path=args.model_path,
        output_path=args.output,
        batch_size=args.batch_size
    )
    
    if results is None:
        logger.error("预测失败!")
        sys.exit(1)
    else:
        logger.info("预测成功完成!")

if __name__ == "__main__":
    main()