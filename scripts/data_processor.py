
import json
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
import re
from typing import List, Dict, Tuple
import logging
import random
import numpy as np
from sklearn.model_selection import train_test_split

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"随机数种子已设置为: {seed}")

class SentimentDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int] = None, tokenizer=None, max_length: int = 512):
        """
        初始化数据集
        
        Args:
            texts: 文本列表
            labels: 标签列表（测试集为None）
            tokenizer: BERT tokenizer
            max_length: 最大序列长度
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        
        # 文本预处理
        text = self.preprocess_text(text)
        
        # 使用tokenizer编码文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 返回编码结果
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }
        
        # 如果有标签，添加标签
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            
        return item
    
    def preprocess_text(self, text: str) -> str:
        # 转换为小写
        text = text.lower()
        
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 移除特殊字符（保留基本标点）
        text = re.sub(r'[^\w\s.,!?;:]', '', text)
        
        # 去除首尾空白
        text = text.strip()
        
        return text

class DataProcessor:
    """数据处理器"""
    
    def __init__(self, tokenizer_name: str = 'bert-base-uncased', max_length: int = 512, seed: int = 42):
        """
        初始化数据处理器
        
        Args:
            tokenizer_name: BERT模型名称
            max_length: 最大序列长度
            seed: 随机数种子
        """
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.seed = seed
        
        # 设置随机数种子
        set_seed(seed)
        
    def load_data(self, train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        加载训练和测试数据
        
        Args:
            train_path: 训练数据路径
            test_path: 测试数据路径
            
        Returns:
            训练和测试数据DataFrame
        """
        logger.info(f"加载训练数据: {train_path}")
        with open(train_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        
        logger.info(f"加载测试数据: {test_path}")
        with open(test_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        train_df = pd.DataFrame(train_data)
        test_df = pd.DataFrame(test_data)
        
        logger.info(f"训练数据形状: {train_df.shape}")
        logger.info(f"测试数据形状: {test_df.shape}")
        
        # 检查标签分布
        if 'sentiments' in train_df.columns:
            label_counts = train_df['sentiments'].value_counts()
            logger.info(f"标签分布: {label_counts.to_dict()}")
        
        return train_df, test_df
    
    def create_datasets(self, train_df: pd.DataFrame, test_df: pd.DataFrame, 
                       val_split: float = 0.2) -> Tuple[SentimentDataset, SentimentDataset, SentimentDataset]:
        """
        创建训练、验证和测试数据集
        
        Args:
            train_df: 训练数据
            test_df: 测试数据
            val_split: 验证集比例
            
        Returns:
            训练、验证、测试数据集
        """
        logger.info(f"使用随机数种子 {self.seed} 进行数据分割")
        
        # 使用pandas和sklearn进行更直观的数据分割
        # 首先检查数据是否有标签列
        if 'sentiments' not in train_df.columns:
            raise ValueError("训练数据必须包含'sentiments'列")
        
        # 使用train_test_split进行分层抽样，保持标签分布
        train_subset, val_subset = train_test_split(
            train_df,
            test_size=val_split,
            random_state=self.seed,  # 使用配置的种子
            stratify=train_df['sentiments'],  # 分层抽样，保持标签比例
            shuffle=True  # 确保数据被打乱
        )
        
        # 重置索引，确保索引连续
        train_subset = train_subset.reset_index(drop=True)
        val_subset = val_subset.reset_index(drop=True)
        
        # 显示分割后的标签分布
        train_label_dist = train_subset['sentiments'].value_counts().sort_index()
        val_label_dist = val_subset['sentiments'].value_counts().sort_index()
        
        logger.info(f"数据分割完成:")
        logger.info(f"  训练集: {len(train_subset)} 条记录")
        logger.info(f"  验证集: {len(val_subset)} 条记录")
        logger.info(f"  训练集标签分布: {train_label_dist.to_dict()}")
        logger.info(f"  验证集标签分布: {val_label_dist.to_dict()}")
        
        # 创建数据集
        train_dataset = SentimentDataset(
            texts=train_subset['reviews'].tolist(),
            labels=train_subset['sentiments'].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
        
        val_dataset = SentimentDataset(
            texts=val_subset['reviews'].tolist(),
            labels=val_subset['sentiments'].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
        
        # 检查测试数据是否有标签
        test_labels = None
        if 'sentiments' in test_df.columns:
            test_labels = test_df['sentiments'].tolist()
        
        test_dataset = SentimentDataset(
            texts=test_df['reviews'].tolist(),
            labels=test_labels,
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
        
        logger.info(f"训练集大小: {len(train_dataset)}")
        logger.info(f"验证集大小: {len(val_dataset)}")
        logger.info(f"测试集大小: {len(test_dataset)}")
        
        return train_dataset, val_dataset, test_dataset
    
    def create_dataloaders(self, train_dataset: SentimentDataset, val_dataset: SentimentDataset,
                          batch_size: int = 16, num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        return train_loader, val_loader

def main():
    """测试数据处理器"""
    processor = DataProcessor()
    
    # 加载数据
    train_df, test_df = processor.load_data(
        train_path='../data/train.json',
        test_path='../data/test.json'
    )
    
    # 创建数据集
    train_dataset, val_dataset, test_dataset = processor.create_datasets(train_df, test_df)
    
    # 创建数据加载器
    train_loader, val_loader = processor.create_dataloaders(train_dataset, val_dataset)
    
    # 测试一个批次
    for batch in train_loader:
        print(f"输入形状: {batch['input_ids'].shape}")
        print(f"注意力掩码形状: {batch['attention_mask'].shape}")
        print(f"标签形状: {batch['labels'].shape}")
        break

if __name__ == "__main__":
    main()





















