"""
按照原始划分方法重新划分验证集，使用最佳模型进行预测和评价
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import logging
from typing import Dict, List, Tuple

# 添加scripts目录到Python路径
sys.path.append('/home/xingpeng001/6483_miniproject/bert_sentiment_analysis')
scripts_path = os.path.join(os.path.dirname(__file__), 'scripts')
if scripts_path not in sys.path:
    sys.path.insert(0, scripts_path)

from data_processor import DataProcessor
from evaluator import SentimentEvaluator

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ValidationWithOriginalSplit:
    """使用原始划分方法进行验证"""
    
    def __init__(self, config_path: str = 'configs/config.json'):
        """
        初始化验证器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self.load_config(config_path)
        self.data_processor = None
        self.evaluator = None
        
        # 处理相对路径
        self._resolve_paths()
        
        # 创建必要的目录
        self._create_directories()
    
    def load_config(self, config_path: str) -> dict:
        """加载配置文件"""
        if not os.path.isabs(config_path):
            main_dir = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(main_dir, config_path)
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        return config
    
    def _resolve_paths(self):
        """解析相对路径为绝对路径"""
        main_dir = os.path.dirname(os.path.abspath(__file__))
        
        path_keys = ['model_save_path', 'results_path', 'data_path']
        
        for key in path_keys:
            if key in self.config and not os.path.isabs(self.config[key]):
                self.config[key] = os.path.join(main_dir, self.config[key])
    
    def _create_directories(self):
        """创建必要的目录"""
        directories = [
            self.config['model_save_path'],
            self.config['results_path'],
            os.path.join(self.config['results_path'], 'validation_original_split')
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def prepare_data_with_original_split(self):
        """使用原始划分方法准备数据"""
        logger.info("=== 使用原始划分方法准备数据 ===")
        
        # 初始化数据处理器
        self.data_processor = DataProcessor(
            tokenizer_name=self.config['model_name'],
            max_length=self.config['max_length'],
            seed=self.config.get('seed', 42)
        )
        
        # 加载数据
        train_path = os.path.join(self.config['data_path'], 'train.json')
        test_path = os.path.join(self.config['data_path'], 'test.json')
        
        train_df, test_df = self.data_processor.load_data(train_path, test_path)
        
        # 使用原始方法创建数据集（与训练时完全相同的划分）
        train_dataset, val_dataset, test_dataset = self.data_processor.create_datasets(
            train_df, test_df, val_split=self.config['val_split']
        )
        
        # 保存验证集数据到文件
        self.save_validation_data(val_dataset)
        
        # 创建验证数据加载器
        val_loader, _ = self.data_processor.create_dataloaders(
            val_dataset, val_dataset,
            batch_size=self.config['batch_size'],
            num_workers=self.config['num_workers']
        )
        
        logger.info(f"验证集大小: {len(val_dataset)}")
        logger.info("数据准备完成")
        
        return val_dataset, val_loader
    
    def save_validation_data(self, val_dataset):
        """保存验证集数据到文件"""
        logger.info("保存验证集数据...")
        
        # 提取验证集文本和标签
        val_texts = val_dataset.texts
        val_labels = val_dataset.labels
        
        # 创建验证集DataFrame
        val_df = pd.DataFrame({
            'reviews': val_texts,
            'sentiments': val_labels
        })
        
        # 保存到CSV文件
        val_save_path = os.path.join(
            self.config['results_path'], 
            'validation_original_split', 
            'validation_set.csv'
        )
        val_df.to_csv(val_save_path, index=False, encoding='utf-8')
        
        # 保存到JSON文件
        val_json_path = os.path.join(
            self.config['results_path'], 
            'validation_original_split', 
            'validation_set.json'
        )
        val_data = val_df.to_dict('records')
        with open(val_json_path, 'w', encoding='utf-8') as f:
            json.dump(val_data, f, ensure_ascii=False, indent=2)
        
        # 统计标签分布
        label_counts = val_df['sentiments'].value_counts().sort_index()
        logger.info(f"验证集标签分布: {label_counts.to_dict()}")
        
        logger.info(f"验证集数据已保存到: {val_save_path}")
        logger.info(f"验证集JSON已保存到: {val_json_path}")
    
    def load_best_model(self):
        """加载最佳模型"""
        logger.info("=== 加载最佳模型 ===")
        
        model_path = os.path.join(self.config['model_save_path'], 'best_model')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"最佳模型不存在: {model_path}")
        
        # 初始化评估器
        self.evaluator = SentimentEvaluator(
            model_path=model_path,
            device=self.config['device']
        )
        
        logger.info(f"最佳模型已从 {model_path} 加载")
    
    def predict_validation_set(self, val_dataset):
        """在验证集上进行预测"""
        logger.info("=== 在验证集上进行预测 ===")
        
        # 提取验证集文本
        val_texts = val_dataset.texts
        
        # 进行预测
        predictions, confidences = self.evaluator.predict_batch(
            val_texts, batch_size=self.config['batch_size']
        )
        
        logger.info(f"预测完成，共 {len(predictions)} 条预测结果")
        
        return predictions, confidences
    
    def evaluate_predictions(self, val_dataset, predictions, confidences):
        """评价预测结果"""
        logger.info("=== 评价预测结果 ===")
        
        # 获取真实标签
        true_labels = val_dataset.labels
        
        # 计算基本指标
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )
        
        # 计算混淆矩阵
        cm = confusion_matrix(true_labels, predictions)
        
        # 生成分类报告
        class_names = ['负面', '正面']
        report = classification_report(
            true_labels, predictions, 
            target_names=class_names, 
            output_dict=True
        )
        
        # 整理结果
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': predictions.tolist(),
            'true_labels': true_labels,
            'confidences': confidences.tolist() if isinstance(confidences, np.ndarray) else confidences
        }
        
        # 保存结果
        results_path = os.path.join(
            self.config['results_path'], 
            'validation_original_split', 
            'validation_results.json'
        )
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 打印结果
        logger.info("=== 验证集评估结果 ===")
        logger.info(f"准确率: {accuracy:.4f}")
        logger.info(f"精确率: {precision:.4f}")
        logger.info(f"召回率: {recall:.4f}")
        logger.info(f"F1分数: {f1:.4f}")
        
        logger.info("\n=== 混淆矩阵 ===")
        logger.info(f"真实\\预测  负面  正面")
        logger.info(f"负面      {cm[0,0]:4d}  {cm[0,1]:4d}")
        logger.info(f"正面      {cm[1,0]:4d}  {cm[1,1]:4d}")
        
        logger.info(f"\n结果已保存到: {results_path}")
        
        return results
    
    def analyze_errors(self, val_dataset, predictions, confidences):
        """分析错误预测"""
        logger.info("=== 分析错误预测 ===")
        
        true_labels = val_dataset.labels
        val_texts = val_dataset.texts
        
        # 找出错误预测的索引
        error_indices = np.where(np.array(true_labels) != np.array(predictions))[0]
        
        logger.info(f"错误预测数量: {len(error_indices)} / {len(predictions)}")
        logger.info(f"错误率: {len(error_indices) / len(predictions):.4f}")
        
        # 分析错误类型
        false_negatives = []  # 预测为负面，实际为正面
        false_positives = []  # 预测为正面，实际为负面
        
        for idx in error_indices:
            true_label = true_labels[idx]
            pred_label = predictions[idx]
            text = val_texts[idx]
            confidence = confidences[idx]
            
            error_info = {
                'index': int(idx),
                'text': text,
                'true_label': int(true_label),
                'predicted_label': int(pred_label),
                'confidence': float(confidence),
                'true_sentiment': '正面' if true_label == 1 else '负面',
                'predicted_sentiment': '正面' if pred_label == 1 else '负面'
            }
            
            if true_label == 1 and pred_label == 0:
                false_negatives.append(error_info)
            elif true_label == 0 and pred_label == 1:
                false_positives.append(error_info)
        
        # 保存错误分析结果
        error_analysis = {
            'total_errors': len(error_indices),
            'error_rate': len(error_indices) / len(predictions),
            'false_negatives': false_negatives,
            'false_positives': false_positives,
            'false_negative_count': len(false_negatives),
            'false_positive_count': len(false_positives)
        }
        
        error_path = os.path.join(
            self.config['results_path'], 
            'validation_original_split', 
            'error_analysis.json'
        )
        with open(error_path, 'w', encoding='utf-8') as f:
            json.dump(error_analysis, f, ensure_ascii=False, indent=2)
        
        # 打印错误分析
        logger.info(f"假阴性 (预测负面，实际正面): {len(false_negatives)} 条")
        logger.info(f"假阳性 (预测正面，实际负面): {len(false_positives)} 条")
        
        # 显示一些错误示例
        logger.info("\n=== 错误预测示例 ===")
        for i, error in enumerate(false_negatives[:5]):
            logger.info(f"假阴性示例 {i+1}:")
            logger.info(f"  文本: {error['text'][:100]}...")
            logger.info(f"  真实: {error['true_sentiment']}, 预测: {error['predicted_sentiment']}")
            logger.info(f"  置信度: {error['confidence']:.4f}")
        
        for i, error in enumerate(false_positives[:5]):
            logger.info(f"假阳性示例 {i+1}:")
            logger.info(f"  文本: {error['text'][:100]}...")
            logger.info(f"  真实: {error['true_sentiment']}, 预测: {error['predicted_sentiment']}")
            logger.info(f"  置信度: {error['confidence']:.4f}")
        
        logger.info(f"错误分析结果已保存到: {error_path}")
        
        return error_analysis
    
    def run_validation(self):
        """运行完整的验证流程"""
        logger.info("开始使用原始划分方法进行验证")
        
        try:
            # 1. 准备数据（使用原始划分方法）
            val_dataset, val_loader = self.prepare_data_with_original_split()
            
            # 2. 加载最佳模型
            self.load_best_model()
            
            # 3. 在验证集上进行预测
            predictions, confidences = self.predict_validation_set(val_dataset)
            
            # 4. 评价预测结果
            results = self.evaluate_predictions(val_dataset, predictions, confidences)
            
            # 5. 分析错误预测
            error_analysis = self.analyze_errors(val_dataset, predictions, confidences)
            
            logger.info("验证流程执行成功!")
            
            return {
                'validation_results': results,
                'error_analysis': error_analysis
            }
            
        except Exception as e:
            logger.error(f"验证流程执行失败: {str(e)}")
            raise

def main():
    """主函数"""
    validator = ValidationWithOriginalSplit()
    results = validator.run_validation()
    
    print("\n=== 验证完成 ===")
    print(f"验证集准确率: {results['validation_results']['accuracy']:.4f}")
    print(f"验证集F1分数: {results['validation_results']['f1_score']:.4f}")
    print(f"错误预测数量: {results['error_analysis']['total_errors']}")
    print(f"错误率: {results['error_analysis']['error_rate']:.4f}")

if __name__ == "__main__":
    main()
