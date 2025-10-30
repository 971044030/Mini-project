"""
BERT模型训练器
实现模型训练、验证和保存功能
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import numpy as np
import os
import logging
from tqdm import tqdm
import json
from typing import Dict, List, Tuple
import time
import copy
from torch.utils.tensorboard import SummaryWriter

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EarlyStopping:
    """早停机制类"""
    
    def __init__(self, patience: int = 3, min_delta: float = 0.001, 
                 mode: str = 'max', restore_best_weights: bool = True):
        """
        初始化早停机制
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        
        self.counter = 0
        self.best_score = None
        self.best_weights = None
        self.early_stop = False
        
        if mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        else:
            self.monitor_op = np.greater
    
    def __call__(self, val_score: float, model: nn.Module) -> bool:

        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(model)
        elif self.monitor_op(val_score, self.best_score + self.min_delta):
            self.best_score = val_score
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            logger.info(f'早停计数器: {self.counter}/{self.patience}')
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights:
                    logger.info('恢复最佳权重')
                    model.load_state_dict(self.best_weights)
        
        return self.early_stop
    
    def save_checkpoint(self, model: nn.Module):
        if self.restore_best_weights:
            self.best_weights = copy.deepcopy(model.state_dict())

class SentimentTrainer:
    def __init__(self, model_name: str = 'bert-base-uncased', num_labels: int = 2, 
                 device: str = 'auto', model_save_path: str = '../models',
                 early_stopping_patience: int = 3, early_stopping_min_delta: float = 0.00001,
                 use_tensorboard: bool = True, tensorboard_log_dir: str = './logs/tensorboard',
                 tensorboard_log_interval: int = 10):
        # 自动检测设备
        if device == 'auto' or not device:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        self.model_save_path = model_save_path
        self.use_tensorboard = use_tensorboard
        self.tensorboard_log_interval = tensorboard_log_interval
        
        # 创建模型保存目录
        os.makedirs(model_save_path, exist_ok=True)
        
        # 初始化TensorBoard
        if self.use_tensorboard:
            os.makedirs(tensorboard_log_dir, exist_ok=True)
            self.writer = SummaryWriter(tensorboard_log_dir)
            logger.info(f"TensorBoard日志目录: {tensorboard_log_dir}")
        else:
            self.writer = None
        
        # 初始化模型和tokenizer
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            output_attentions=False,
            output_hidden_states=False
        )
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model.to(self.device)
        
        # 初始化早停机制
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            mode='max',  # F1分数越大越好
            restore_best_weights=True
        )
        
        logger.info(f"使用设备: {self.device}")
        logger.info(f"模型参数数量: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"早停机制: patience={early_stopping_patience}, min_delta={early_stopping_min_delta}")
        if self.use_tensorboard:
            logger.info(f"TensorBoard记录间隔: {tensorboard_log_interval} steps")
        
    def setup_training(self, train_loader, val_loader, learning_rate: float = 2e-5,
                      num_epochs: int = 3, warmup_steps: int = 500):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.global_step = 0
        
        # 优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            eps=1e-8
        )
        
        # 学习率调度器
        total_steps = len(train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # # 损失函数
        # self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"总训练步数: {total_steps}")
        logger.info(f"预热步数: {warmup_steps}")
        
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0
        predictions = []
        true_labels = []
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        
        for batch_idx, batch in enumerate(progress_bar):
            # 将数据移到设备
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新参数
            self.optimizer.step()
            self.scheduler.step()
            
            # 更新全局步数
            self.global_step += 1
            
            # 统计
            total_loss += loss.item()
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            
            # TensorBoard日志记录
            if self.use_tensorboard and self.global_step % self.tensorboard_log_interval == 0:
                current_lr = self.scheduler.get_last_lr()[0]
                self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                self.writer.add_scalar('Train/Learning_Rate', current_lr, self.global_step)
                self.writer.add_scalar('Train/Avg_Loss', total_loss/(batch_idx+1), self.global_step)
            
            # 更新进度条
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{total_loss/(batch_idx+1):.4f}'
            })
        
        # 计算指标
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )
        
        # 记录epoch级别的训练指标到TensorBoard
        if self.use_tensorboard:
            self.writer.add_scalar('Epoch/Train_Loss', avg_loss, epoch)
            self.writer.add_scalar('Epoch/Train_Accuracy', accuracy, epoch)
            self.writer.add_scalar('Epoch/Train_Precision', precision, epoch)
            self.writer.add_scalar('Epoch/Train_Recall', recall, epoch)
            self.writer.add_scalar('Epoch/Train_F1', f1, epoch)
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def validate(self, epoch: int = 0) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validating'):
                # 将数据移到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # 前向传播
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                # 统计
                total_loss += loss.item()
                predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        # 计算指标
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )
        
        # 记录验证指标到TensorBoard
        if self.use_tensorboard:
            self.writer.add_scalar('Epoch/Val_Loss', avg_loss, epoch)
            self.writer.add_scalar('Epoch/Val_Accuracy', accuracy, epoch)
            self.writer.add_scalar('Epoch/Val_Precision', precision, epoch)
            self.writer.add_scalar('Epoch/Val_Recall', recall, epoch)
            self.writer.add_scalar('Epoch/Val_F1', f1, epoch)
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def train(self, save_best: bool = True, use_early_stopping: bool = True) -> Dict[str, List[float]]:
        history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_f1': []
        }
        
        best_f1 = 0
        best_epoch = 0
        
        logger.info("开始训练...")
        if use_early_stopping:
            logger.info("启用早停机制")
        start_time = time.time()
        
        for epoch in range(self.num_epochs):
            logger.info(f"\n=== Epoch {epoch+1}/{self.num_epochs} ===")
            
            # 训练
            train_metrics = self.train_epoch(epoch)
            
            # 验证
            val_metrics = self.validate(epoch)
            
            # 记录历史
            history['train_loss'].append(train_metrics['loss'])
            history['train_accuracy'].append(train_metrics['accuracy'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_accuracy'].append(val_metrics['accuracy'])
            history['val_f1'].append(val_metrics['f1'])
            
            # 打印指标
            logger.info(f"训练 - Loss: {train_metrics['loss']:.4f}, Accuracy: {train_metrics['accuracy']:.4f}")
            logger.info(f"验证 - Loss: {val_metrics['loss']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}")
            
            # 保存最佳模型
            if save_best and val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                best_epoch = epoch
                self.save_model('best_model')
                logger.info(f"保存最佳模型 (F1: {best_f1:.4f})")
            
            # 早停检查
            if use_early_stopping:
                if self.early_stopping(val_metrics['f1'], self.model):
                    logger.info(f"早停触发! 在第 {epoch+1} 个epoch停止训练")
                    logger.info(f"最佳F1分数: {self.early_stopping.best_score:.4f}")
                    break
        
        training_time = time.time() - start_time
        logger.info(f"\n训练完成! 总时间: {training_time:.2f}秒")
        logger.info(f"最佳F1分数: {best_f1:.4f} (Epoch {best_epoch+1})")
        
        # 记录模型图到TensorBoard
        if self.use_tensorboard:
            # 记录模型结构
            dummy_input = torch.randint(0, 1000, (1, 128)).to(self.device)  # 示例输入
            dummy_attention_mask = torch.ones(1, 128).to(self.device)
            try:
                self.writer.add_graph(self.model, (dummy_input, dummy_attention_mask))
            except Exception as e:
                logger.warning(f"无法记录模型图: {e}")
            
            # 关闭TensorBoard writer
            self.writer.close()
            logger.info("TensorBoard日志已保存")
        
        # 保存训练历史
        with open(os.path.join(self.model_save_path, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        
        return history
    
    def save_model(self, model_name: str = 'final_model'):

        model_path = os.path.join(self.model_save_path, model_name)
        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)
        logger.info(f"模型和tokenizer已保存到: {model_path}")
    
    def load_model(self, model_path: str):
        """
        加载模型
        
        Args:
            model_path: 模型路径
        """
        self.model = BertForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        logger.info(f"模型已从 {model_path} 加载")

def main():
    """测试训练器"""
    from data_processor import DataProcessor
    
    # 初始化数据处理器
    processor = DataProcessor()
    
    # 加载数据
    train_df, test_df = processor.load_data(
        train_path='../../train.json',
        test_path='../../test.json'
    )
    
    # 创建数据集和数据加载器
    train_dataset, val_dataset, test_dataset = processor.create_datasets(train_df, test_df)
    train_loader, val_loader = processor.create_dataloaders(train_dataset, val_dataset, batch_size=8)
    
    # 初始化训练器
    trainer = SentimentTrainer()
    trainer.setup_training(train_loader, val_loader, num_epochs=1)
    
    # 训练模型
    history = trainer.train()
    
    print("训练完成!")

if __name__ == "__main__":
    main()



