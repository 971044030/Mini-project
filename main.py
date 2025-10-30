
import os
import sys
import json
import argparse
import logging
from pathlib import Path
import pandas as pd
sys.path.append('/home/xingpeng001/6483_miniproject/bert_sentiment_analysis')

# 添加scripts目录到Python路径
scripts_path = os.path.join(os.path.dirname(__file__), 'scripts')
if scripts_path not in sys.path:
    sys.path.insert(0, scripts_path)

from data_processor import DataProcessor
from trainer import SentimentTrainer
from evaluator import SentimentEvaluator

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SentimentAnalysisPipeline:
    
    def __init__(self, config: dict):
        self.config = config
        self.data_processor = None
        self.trainer = None
        self.evaluator = None
        
        # 处理相对路径，转换为绝对路径
        self._resolve_paths()
        
        # 创建必要的目录
        self._create_directories()
    
    def _resolve_paths(self):
        main_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 需要处理的路径键
        path_keys = ['model_save_path', 'results_path', 'data_path']
        
        for key in path_keys:
            if key in self.config and not os.path.isabs(self.config[key]):
                self.config[key] = os.path.join(main_dir, self.config[key])
    
    def _create_directories(self):
        directories = [
            self.config['model_save_path'],
            self.config['results_path'],
            self.config['data_path']
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def prepare_data(self):
        logger.info("=== 数据准备阶段 ===")
        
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
        
        # 创建数据集
        train_dataset, val_dataset, test_dataset = self.data_processor.create_datasets(
            train_df, test_df, val_split=self.config['val_split']
        )
        
        # 创建数据加载器
        train_loader, val_loader = self.data_processor.create_dataloaders(
            train_dataset, val_dataset,
            batch_size=self.config['batch_size'],
            num_workers=self.config['num_workers']
        )
        
        # 保存数据加载器供后续使用
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_dataset = val_dataset  # 保存验证集
        self.test_dataset = test_dataset
        
        logger.info("数据准备完成")
        return train_loader, val_loader, test_dataset
    
    def train_model(self, train_loader, val_loader):
        """训练模型"""
        logger.info("=== 模型训练阶段 ===")
        
        # 初始化训练器
        self.trainer = SentimentTrainer(
            model_name=self.config['model_name'],
            num_labels=self.config['num_labels'],
            device=self.config['device'],
            model_save_path=self.config['model_save_path'],
            early_stopping_patience=self.config.get('early_stopping_patience', 3),
            early_stopping_min_delta=self.config.get('early_stopping_min_delta', 0.001),
            use_tensorboard=self.config.get('use_tensorboard', True),
            tensorboard_log_dir=self.config.get('tensorboard_log_dir', './logs/tensorboard'),
            tensorboard_log_interval=self.config.get('tensorboard_log_interval', 10)
        )
        
        # 设置训练参数
        self.trainer.setup_training(
            train_loader, val_loader,
            learning_rate=self.config['learning_rate'],
            num_epochs=self.config['num_epochs'],
            warmup_steps=self.config['warmup_steps']
        )
        
        # 训练模型
        history = self.trainer.train(
            save_best=True, 
            use_early_stopping=self.config.get('use_early_stopping', True)
        )
        
        # 保存最终模型
        self.trainer.save_model('final_model')
        
        logger.info("模型训练完成")
        return history
    
    def evaluate_model(self, val_dataset):
        """评估模型（使用验证集）"""
        logger.info("=== 模型评估阶段 ===")
        
        # 初始化评估器
        model_path = os.path.join(self.config['model_save_path'], 'best_model')
        self.evaluator = SentimentEvaluator(
            model_path=model_path,
            device=self.config['device']
        )
        
        # 创建验证数据加载器
        val_loader, _ = self.data_processor.create_dataloaders(
            val_dataset, val_dataset,
            batch_size=self.config['batch_size'],
            num_workers=self.config['num_workers']
        )
        
        # 评估模型
        results = self.evaluator.evaluate(
            val_loader,
            save_results=True,
            results_path=self.config['results_path']
        )
        
        logger.info("模型评估完成")
        return results
    
    def predict_test_set(self):
        """预测测试集并生成CSV文件"""
        logger.info("=== 测试集预测阶段 ===")
        
        # 加载测试数据
        test_path = os.path.join(self.config['data_path'], 'test.json')
        with open(test_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        test_texts = [item['reviews'] for item in test_data]
        logger.info(f"加载测试数据: {len(test_texts)} 条")
        
        # 批量预测
        predictions, confidences = self.evaluator.predict_batch(
            test_texts, batch_size=self.config['batch_size']
        )
        
        # 创建结果DataFrame

        results_df = pd.DataFrame({
            'reviews': test_texts,
            'sentiment': predictions
        })
        
        # 保存到results目录
        output_path = os.path.join(self.config['results_path'], 'submission.csv')
        results_df.to_csv(output_path, index=False, encoding='utf-8')
        
        # 统计结果
        sentiment_counts = results_df['sentiment'].value_counts()
        logger.info("=== 预测结果统计 ===")
        logger.info(f"负面情感 (0): {sentiment_counts.get(0, 0)} 条")
        logger.info(f"正面情感 (1): {sentiment_counts.get(1, 0)} 条")
        
        # 显示一些示例结果
        logger.info("\n=== 预测示例 ===")
        for i in range(min(5, len(results_df))):
            text = results_df.iloc[i]['reviews']
            sentiment = results_df.iloc[i]['sentiment']
            confidence = confidences[i]
            sentiment_label = "正面" if sentiment == 1 else "负面"
            logger.info(f"示例 {i+1}:")
            logger.info(f"  文本: {text[:100]}...")
            logger.info(f"  预测: {sentiment_label} (置信度: {confidence:.4f})")
        
        logger.info(f"测试集预测完成，结果保存到: {output_path}")
        return results_df
    
    def run_full_pipeline(self):
        logger.info("开始BERT情感分析完整流程")
        
        try:
            # 1. 准备数据
            train_loader, val_loader, test_dataset = self.prepare_data()
            
            # 2. 训练模型
            history = self.train_model(train_loader, val_loader)
            
            # 3. 评估模型（使用验证集）
            val_results = self.evaluate_model(self.val_dataset)  # 使用验证集
            
            # 4. 预测测试集
            test_predictions = self.predict_test_set()
            
            logger.info("完整流程执行成功!")
            
            return {
                'training_history': history,
                'validation_results': val_results,  # 验证集评估结果
                'test_predictions': test_predictions
            }
            
        except Exception as e:
            logger.error(f"流程执行失败: {str(e)}")
            raise

def load_config(config_path: str) -> dict:

    if not os.path.isabs(config_path):
        main_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(main_dir, config_path)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description='BERT情感分析')
    parser.add_argument('--config', type=str, default='configs/config.json',
                       help='配置文件路径')


if __name__ == "__main__":
    main()


