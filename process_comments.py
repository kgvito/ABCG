#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import glob

def remove_author_info(content):
    """Remove author information lines from file content"""
    lines = content.split('\n')
    filtered_lines = []
    
    for line in lines:
        # Remove lines containing author, email, time information
        if any(pattern in line for pattern in ['# @Author', '# @Email', '# @Time', '# 作者', '# 邮箱', '# 时间']):
            continue
        filtered_lines.append(line)
    
    return '\n'.join(filtered_lines)

def translate_chinese_comments(content):
    """Translate Chinese comments to English"""
    # Chinese comment translation dictionary
    translations = {
        # Common patterns
        '改变为1维': 'Change to 1D',
        '选择随机保留的点的坐标': 'Select random coordinates of points to keep',
        '获取每一列的数据': 'Get data from each column',
        '遍历data_path下的所有文件，找到data_paths中对应的文件，读取数据': 'Iterate through all files in data_path, find files corresponding to data_paths, and read data',
        '读取txt文件': 'Read txt file',
        '删除第一行': 'Delete first row',
        '添加缺失值': 'Add missing values',
        '添加噪声': 'Add noise',
        '拿到没有nan的time和flux和flux_err': 'Get time, flux, and flux_err without nan',
        '平滑': 'Smooth',
        '线性插值并在等距采样上预测': 'Linear interpolation and prediction on equidistant sampling',
        '添加到列表中': 'Add to list',
        '如果times, fluxes和flux_errs的长度不一致，则抛出异常': 'If the lengths of times, fluxes and flux_errs are inconsistent, throw an exception',
        '如果times的长度和labels的长度不一致，则抛出异常': 'If the length of times and labels are inconsistent, throw an exception',
        '计算最长的序列长度': 'Calculate the longest sequence length',
        '将数据转换为字典格式': 'Convert data to dictionary format',
        '保存数据': 'Save data',
        
        # Additional translations from other files
        '如果是分类，则ACC, P, R, F1, ROC_AUC, PR_AUC': 'If classification, then ACC, P, R, F1, ROC_AUC, PR_AUC',
        '计算平均值和标准差': 'Calculate mean and standard deviation',
        '将平均值和标准差保存在pd.DataFrame中，并返回,分类两列，均值和标准差，横向分别为ACC, P, R, F1, ROC_AUC, PR_AUC': 'Save mean and standard deviation in pd.DataFrame and return, classification two columns, mean and standard deviation, horizontal respectively ACC, P, R, F1, ROC_AUC, PR_AUC',
        '保存结果到csv文件': 'Save results to csv file',
        '初始阶段，返回当前学习率': 'Initial stage, return current learning rate',
        'Warmup阶段，线性增加学习率': 'Warmup stage, linearly increase learning rate',
        '余弦退火阶段': 'Cosine annealing stage',
        '避免除零错误': 'Avoid division by zero error',
        '余弦退火公式计算学习率': 'Calculate learning rate using cosine annealing formula',
        'verbose参数已被弃用，不再使用': 'verbose parameter is deprecated, no longer used',
        '强制设为False避免警告': 'Force to False to avoid warnings',
        '不再使用verbose参数，避免弃用警告': 'No longer use verbose parameter to avoid deprecation warnings',
        '禁用学习率打印以避免警告': 'Disable learning rate printing to avoid warnings',
        '不再调用print_lr以避免verbose警告': 'No longer call print_lr to avoid verbose warnings',
        '修复路径构建，使用 os.path.join 确保路径分隔符正确': 'Fix path construction, use os.path.join to ensure correct path separators',
        '创建一个不区分大小写的模型列表': 'Create a case-insensitive model list',
        '获取所有未知参数': 'Get all unknown parameters',
        '获取所有命令行参数': 'Get all command line arguments',
        '过滤掉已知参数': 'Filter out known parameters',
        '跳过参数及其值': 'Skip parameter and its value',
        '处理 --param value 或 -p value 格式': 'Handle --param value or -p value format',
        '添加run参数': 'Add run parameter',
        'args删除已知参数': 'args remove known parameters',
        '传递过滤后的未知参数列表': 'Pass filtered unknown parameter list',
        '存储小写版本的模型名称': 'Store lowercase version of model name',
        '存储原始的模型名称': 'Store original model name',
        '添加run属性': 'Add run attribute',
        '修改这里，使用不区分大小写的模型列表': 'Modify here to use case-insensitive model list',
        '获取原始大小写的模型名称': 'Get original case model name',
        '确定任务类型': 'Determine task type',
        '构建模块路径': 'Build module path',
        '导入模块': 'Import module',
        '将参数列表转换为字典': 'Convert parameter list to dictionary',
        '处理剩余参数列表，转换为字典': 'Process remaining parameter list, convert to dictionary',
        '检查参数是否以-或--开头': 'Check if parameter starts with - or --',
        '移除--前缀': 'Remove -- prefix',
        '收集所有后续不以-开头的值': 'Collect all subsequent values that do not start with -',
        '如果只有一个值，则直接存储，否则存储为列表': 'If there is only one value, store directly, otherwise store as list',
        '更新索引位置': 'Update index position',
        '如果没有值，则将其视为布尔标志': 'If there is no value, treat it as a boolean flag',
        '移除-前缀': 'Remove - prefix',
        '如果参数不以-或--开头，则将其视为位置参数': 'If parameter does not start with - or --, treat it as a positional parameter',
        '获取模块和任务类型': 'Get module and task type',
        '获取模块所在目录': 'Get module directory',
        '参数文件路径': 'Parameter file path',
        '加载参数': 'Load parameters',
        '解析命令行参数': 'Parse command line arguments',
        '更新参数': 'Update parameters',
        '获取参数': 'Get parameters',
        '构建命令': 'Build command',
        '使用原始大小写的模型名称': 'Use original case model name',
        '添加参数': 'Add parameters',
        '列表参数的处理': 'List parameter processing',
        '显示推荐参数': 'Show recommended parameters',
        '运行命令': 'Run command',
        '加载数据': 'Load data',
        '如果是Optuna调参，从trial中获取超参数': 'If Optuna hyperparameter tuning, get hyperparameters from trial',
        '从trial中获取超参数': 'Get hyperparameters from trial',
        '减少epochs和patience以加速调参': 'Reduce epochs and patience to speed up hyperparameter tuning',
        '输出当前Trial的参数组合': 'Output current Trial parameter combination',
        '定义优化器': 'Define optimizer',
        '定义模型': 'Define model',
        '训练模型': 'Train model',
        '评估模型': 'Evaluate model',
        '计算指标': 'Calculate metrics',
        '获取模型参数和FLOPs': 'Get model parameters and FLOPs',
        '加载yaml的配置': 'Load yaml configuration',
        '数据集参数': 'Dataset parameters',
        '模型参数': 'Model parameters',
        '训练参数': 'Training parameters',
        '保存参数': 'Save parameters',
        '添加参数优化相关参数': 'Add parameter optimization related parameters',
        'Optuna 超参数优化参数': 'Optuna hyperparameter optimization parameters',
        '定义需要优化的参数': 'Define parameters to be optimized',
        '运行单次训练评估': 'Run single training evaluation',
        '返回优化目标（这里使用F1分数作为优化目标）': 'Return optimization objective (here using F1 score as optimization objective)',
        '使用Optuna进行超参数优化': 'Use Optuna for hyperparameter optimization',
        '使用最佳参数更新args': 'Update args with best parameters',
        '正常的交叉验证训练': 'Normal cross-validation training',
        '获取当前文件夹路径': 'Get current folder path',
        '增加更多的Dropout层和更强的正则化': 'Add more Dropout layers and stronger regularization',
        '启用Dropout': 'Enable Dropout',
        '添加BatchNorm': 'Add BatchNorm',
        '添加Dropout': 'Add Dropout',
        '初始化权重，减少过拟合': 'Initialize weights to reduce overfitting',
    }
    
    # Replace Chinese comments with English translations
    for chinese, english in translations.items():
        content = content.replace(f'# {chinese}', f'# {english}')
    
    return content

def process_file(file_path):
    """Process a single Python file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Remove author information
        content = remove_author_info(content)
        
        # Translate Chinese comments
        content = translate_chinese_comments(content)
        
        # Write back to file
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"Processed: {file_path}")
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

def main():
    """Main function to process all Python files in pyists directory"""
    # Find all Python files in pyists directory
    pyists_dir = "pyists"
    python_files = glob.glob(os.path.join(pyists_dir, "**/*.py"), recursive=True)
    
    print(f"Found {len(python_files)} Python files to process")
    
    # Process each file
    for file_path in python_files:
        process_file(file_path)
    
    print("Processing completed!")

if __name__ == "__main__":
    main()
