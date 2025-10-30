
import torch
import numpy as np
import pandas as pd
from transformers import BertForSequenceClassification, BertTokenizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import logging
from typing import List, Dict, Tuple
from tqdm import tqdm

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentEvaluator:
    def __init__(self, model_path: str, device: str = 'auto'):
        # 自动检测设备
        if device == 'auto' or not device:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        self.model_path = model_path
        
        # 加载模型和tokenizer
        self.model = BertForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"模型已从 {model_path} 加载")
        logger.info(f"使用设备: {self.device}")
    
    def predict_single(self, text: str) -> Tuple[int, float]:
        # 文本预处理
        text = self.preprocess_text(text)
        
        # 编码
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )
        
        # 移到设备
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(logits, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        return predicted_class, confidence
    
    def predict_batch(self, texts: List[str], batch_size: int = 32) -> Tuple[List[int], List[float]]:
        predictions = []
        confidences = []
        
        # 分批处理
        for i in tqdm(range(0, len(texts), batch_size), desc="预测中"):
            batch_texts = texts[i:i+batch_size]
            
            # 预处理和编码
            batch_encodings = []
            for text in batch_texts:
                text = self.preprocess_text(text)
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=512,
                    return_tensors='pt'
                )
                batch_encodings.append(encoding)
            
            # 合并批次
            input_ids = torch.cat([enc['input_ids'] for enc in batch_encodings], dim=0)
            attention_masks = torch.cat([enc['attention_mask'] for enc in batch_encodings], dim=0)
            
            # 移到设备
            input_ids = input_ids.to(self.device)
            attention_masks = attention_masks.to(self.device)
            
            # 预测
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_masks)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
                batch_predictions = torch.argmax(logits, dim=1).cpu().numpy()
                batch_confidences = torch.max(probabilities, dim=1)[0].cpu().numpy()
            
            predictions.extend(batch_predictions)
            confidences.extend(batch_confidences)
        
        return predictions, confidences
    
    def evaluate(self, test_loader, save_results: bool = True, results_path: str = '../models') -> Dict:
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_confidences = []
        
        logger.info("开始评估...")
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="评估中"):
                # 将数据移到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # 前向传播
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
                
                # 获取预测结果
                predictions = torch.argmax(logits, dim=1)
                confidences = torch.max(probabilities, dim=1)[0]
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())
        
        # 计算指标
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        # 详细分类报告
        class_report = classification_report(
            all_labels, all_predictions, 
            target_names=['负面', '正面'], 
            output_dict=True
        )
        
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_predictions)
        
        # 结果字典
        results = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'classification_report': class_report,
            'confusion_matrix': cm.tolist(),
            'predictions': [int(p) for p in all_predictions],
            'labels': [int(l) for l in all_labels],
            'confidences': [float(c) for c in all_confidences]
        }
        
        # 打印结果
        logger.info(f"评估结果:")
        logger.info(f"准确率: {accuracy:.4f}")
        logger.info(f"精确率: {precision:.4f}")
        logger.info(f"召回率: {recall:.4f}")
        logger.info(f"F1分数: {f1:.4f}")
        
        # 保存结果
        if save_results:
            os.makedirs(results_path, exist_ok=True)
            
            # 保存详细结果
            with open(os.path.join(results_path, 'evaluation_results.json'), 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            # 保存预测结果
            results_df = pd.DataFrame({
                'predictions': all_predictions,
                'labels': all_labels,
                'confidences': all_confidences
            })
            results_df.to_csv(os.path.join(results_path, 'predictions.csv'), index=False)
            
            logger.info(f"结果已保存到: {results_path}")
        
        return results
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = None):
        """
        绘制混淆矩阵
        
        Args:
            cm: 混淆矩阵
            save_path: 保存路径
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['负面', '正面'], 
                   yticklabels=['负面', '正面'])
        plt.title('混淆矩阵')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"混淆矩阵已保存到: {save_path}")
        
        plt.show()
    
    def analyze_errors(self, texts: List[str], predictions: List[int], 
                      labels: List[int], confidences: List[float], 
                      top_k: int = 10) -> Dict:
        # 找出错误预测
        errors = []
        for i, (pred, label, conf) in enumerate(zip(predictions, labels, confidences)):
            if pred != label:
                errors.append({
                    'text': texts[i],
                    'predicted': pred,
                    'true_label': label,
                    'confidence': conf
                })
        
        # 按置信度排序（高置信度的错误更值得关注）
        errors.sort(key=lambda x: x['confidence'], reverse=True)
        
        # 分析结果
        error_analysis = {
            'total_errors': len(errors),
            'error_rate': len(errors) / len(predictions),
            'high_confidence_errors': [e for e in errors if e['confidence'] > 0.8],
            'top_errors': errors[:top_k]
        }
        
        logger.info(f"总错误数: {len(errors)}")
        logger.info(f"错误率: {len(errors) / len(predictions):.4f}")
        logger.info(f"高置信度错误数: {len(error_analysis['high_confidence_errors'])}")
        
        return error_analysis
    
    def preprocess_text(self, text: str) -> str:
        import re
        # 转换为小写
        text = text.lower()
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符（保留基本标点）
        text = re.sub(r'[^\w\s.,!?;:]', '', text)
        # 去除首尾空白
        text = text.strip()
        return text

def main():
    """测试评估器"""
    from data_processor import DataProcessor
    
    # 初始化数据处理器
    processor = DataProcessor()
    
    # 加载数据
    train_df, test_df = processor.load_data(
        train_path='../../train.json',
        test_path='../../test.json'
    )
    
    # 创建测试数据集（需要标签用于评估）
    # 注意：实际测试集没有标签，这里用训练集的一部分作为示例
    test_subset = train_df.tail(100)  # 取最后100条作为测试
    test_dataset = processor.create_datasets(train_df, test_subset)[2]  # 获取测试数据集
    test_loader, _ = processor.create_dataloaders(test_dataset, test_dataset, batch_size=16)
    
    # 初始化评估器（需要先训练模型）
    # evaluator = SentimentEvaluator('../models/best_model')
    
    # 评估模型
    # results = evaluator.evaluate(test_loader)
    
    print("评估器测试完成!")

if __name__ == "__main__":
    main()























