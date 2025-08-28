#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Latent SDE 分类模型

该模块实现了基于随机微分方程的时间序列分类模型。
Latent SDE 通过引入随机性来建模数据中的不确定性，
相比确定性的 Neural ODE，能够更好地处理噪声和不确定性。
"""

import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

from pyists.classification.base import BaseNNClassifier
from .core import _LatentSDE
from .data import DatasetForLatentSDE, variable_time_collate_fn, create_latentsde_dataloader


class LatentSDE(BaseNNClassifier):
    """
    Latent SDE 分类模型
    
    基于随机微分方程的时间序列分类模型，能够建模数据中的随机性和不确定性。
    适用于不规则采样的时间序列数据分类任务。
    
    主要特点:
    - 使用随机微分方程建模时间序列的动态演化
    - 通过变分推断学习潜在动力学
    - 能够量化预测不确定性
    - 支持不规则采样的时间序列数据
    """
    
    def __init__(
        self,
        n_features,
        n_hidden=64,
        n_classes=2,
        interpolation='cubic',
        hidden_hidden_channels=64,
        num_hidden_layers=2,
        static_dim=0,
        class_weight=None,
        dropout=0.3,  # 增加dropout以减少过拟合
        kl_weight=0.01,  # 减少KL权重，避免过度正则化
        recon_weight=0.001,  # 减少重构权重，专注于分类任务
        dt=1e-2,
        method='euler',
        uniform_sampling=False,
        batch_size=32,
        epochs=100,
        patience=20,
        optimizer=None,
        learning_rate=3e-4,
        weight_decay=1e-4,
        num_workers=0,
        device=None,
        saving_path=None,
        model_saving_strategy="better",
        verbose=True,
    ):
        """
        初始化 Latent SDE 分类模型
        
        参数:
            n_features: 输入特征数量
            n_hidden: 隐藏层维度
            n_classes: 分类类别数量
            interpolation: 插值方法，'cubic' 或 'linear'
            hidden_hidden_channels: 内部网络隐藏层维度
            num_hidden_layers: 内部网络隐藏层数量
            static_dim: 静态特征维度（0表示不使用静态特征）
            class_weight: 类别权重，用于处理不平衡数据
            uniform_sampling: 是否使用等距采样，与Latent ODE保持一致
            batch_size: 批次大小
            epochs: 训练轮数
            patience: 早停耐心值
            optimizer: 优化器类型
            learning_rate: 学习率
            weight_decay: 权重衰减
            num_workers: 数据加载线程数
            device: 计算设备
            saving_path: 模型保存路径
            model_saving_strategy: 模型保存策略
            verbose: 是否显示详细训练信息
        """
        super().__init__(
            n_classes=n_classes,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience if patience is not None else max(1, min(epochs - 1, epochs // 5)),  # 确保patience < epochs
            num_workers=num_workers,
            device=device,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )
        
        self.n_features = n_features
        self.n_hidden = n_hidden
        self.interpolation = interpolation
        self.hidden_hidden_channels = hidden_hidden_channels
        self.num_hidden_layers = num_hidden_layers
        self.static_dim = static_dim
        self.class_weight = class_weight
        self.dropout = dropout
        self.kl_weight = kl_weight
        self.recon_weight = recon_weight
        self.dt = dt
        self.method = method
        self.uniform_sampling = uniform_sampling
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # 创建模型
        self.model = _LatentSDE(
            n_features=n_features,
            n_hidden=n_hidden,
            n_classes=n_classes,
            interpolation=interpolation,
            hidden_hidden_channels=hidden_hidden_channels,
            num_hidden_layers=num_hidden_layers,
            static_dim=static_dim,
            class_weight=class_weight,
            dropout=dropout,
            kl_weight=kl_weight,
            recon_weight=recon_weight,
            dt=dt,
            method=method,
            device=self.device,
        )
        
        self._send_model_to_given_device()
        self._print_model_size()
        
        # set up the optimizer
        self.optimizer = optimizer
        
        # set up the optimizer
        self.optimizer.init_optimizer(self.model.parameters())
        
        # 设置学习率调度器（如果优化器有的话）
        if hasattr(self.optimizer, 'lr_scheduler') and self.optimizer.lr_scheduler is not None:
            self.scheduler = self.optimizer.lr_scheduler
            # 初始化调度器
            self.scheduler.init_scheduler(self.optimizer.torch_optimizer)
        else:
            self.scheduler = None
    
    def _assemble_input_for_training(self, data: dict) -> dict:
        """
        为训练准备输入数据
        
        参数:
            data: 包含训练数据的字典
        
        返回:
            处理后的输入数据字典
        """
        # 将数据移动到指定设备，使用与latent ode一致的字段名
        inputs = {
            "observed_data": data["observed_data"].to(self.device),
            "observed_tp": data["observed_tp"].to(self.device),
            "observed_mask": data["observed_mask"].to(self.device),
            "labels": data["labels"].to(self.device),
        }
        
        # 如果有静态特征，也移动到设备
        if "static" in data:
            inputs["static"] = data["static"].to(self.device)
        
        return inputs
    
    def _assemble_input_for_validating(self, data: dict) -> dict:
        """
        为验证准备输入数据
        
        参数:
            data: 包含验证数据的字典
        
        返回:
            处理后的输入数据字典
        """
        return self._assemble_input_for_training(data)
    
    def _assemble_input_for_testing(self, data: dict) -> dict:
        """
        为测试准备输入数据
        
        参数:
            data: 包含测试数据的字典
        
        返回:
            处理后的输入数据字典
        """
        # 测试时不需要标签，使用与latent ode一致的字段名
        inputs = {
            "observed_data": data["observed_data"].to(self.device),
            "observed_tp": data["observed_tp"].to(self.device),
            "observed_mask": data["observed_mask"].to(self.device),
        }
        
        # 如果有静态特征，也移动到设备
        if "static" in data:
            inputs["static"] = data["static"].to(self.device)
        
        return inputs
    
    def fit(
        self,
        train_set: dict,
        val_set: dict = None,
        file_type: str = "array",
    ) -> dict:
        """
        训练模型
        
        参数:
            train_set: 训练数据集
            val_set: 验证数据集
            file_type: 文件类型
        
        返回:
            训练历史字典
        """
        # 创建训练数据加载器，使用与latent ode一致的方式
        training_set = DatasetForLatentSDE(train_set, return_y=True, file_type=file_type)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # 设置为0避免CUDA多进程冲突
            collate_fn=lambda batch: variable_time_collate_fn(
                 batch, device=self.device, data_type="train"
             ),
        )
        
        # 创建验证数据加载器（如果提供）
        val_loader = None
        if val_set is not None:
            val_set_dataset = DatasetForLatentSDE(val_set, return_y=True, file_type=file_type)
            val_loader = DataLoader(
                val_set_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,  # 设置为0避免CUDA多进程冲突
                collate_fn=lambda batch: variable_time_collate_fn(
                     batch, device=self.device, data_type="val"
                 ),
            )
        
        # 执行训练
        training_history = self._train_model(
            training_loader,
            val_loader,
        )
        
        return training_history
    
    def predict(
        self,
        test_set: dict,
        file_type: str = "array",
    ) -> dict:
        """
        使用训练好的模型进行预测
        
        参数:
            test_set: 测试数据集
            file_type: 文件类型
        
        返回:
            包含预测结果的字典
        """
        # 创建测试数据加载器，使用与latent ode一致的方式
        test_set_dataset = DatasetForLatentSDE(
            test_set,
            return_y=False,
            file_type=file_type,
        )
        test_loader = DataLoader(
            test_set_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=lambda batch: variable_time_collate_fn(
                batch, device=self.device, data_type="test"
            ),
        )
        classification_collector = []
        with torch.no_grad():
            for idx, data in enumerate(test_loader):
                inputs = self._assemble_input_for_testing(data)
                results = self.model.forward(inputs, training=False)
                prediction = results["classification_pred"]
                classification_collector.append(prediction)

        classification = torch.cat(classification_collector).cpu().detach().numpy()

        result_dict = {
            "classification": classification,
        }
        return result_dict
    
    def classify(
        self,
        test_set: dict,
        file_type: str = "array",
    ) -> np.ndarray:
        """
        对测试数据进行分类
        
        参数:
            test_set: 测试数据集
            file_type: 文件类型
        
        返回:
            分类结果数组
        """
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["classification"]