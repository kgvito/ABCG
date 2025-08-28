"""ABCG hyperparameter search module"""

import os
import json
from datetime import datetime
import optuna
from pyists.classification import ABCG
from pyists.classification.abcg.data_process.data_processing import preprocess_data
from pyists.data.dataset.utils.split import split_dataset
from pyists.experiments.utils.weight import get_class_weight
from pyists.experiments.utils.scheduler import choose_scheduler
from pyists.optim.utils import get_optimizer
from pyists.utils.logging import logger
from pyists.utils.metrics import calc_binary_classification_metrics
from pyists.utils.random import set_random_seed
from pyists.experiments.classification.parameters_search import objective


def train_with_trial(args, seed=42, trial=None):
    """
    Train ABCG model with trial parameters

    Args:
        args: parameter namespace
        seed: random seed
        trial: Optuna trial object, for hyperparameter optimization

    Returns:
        metrics: evaluation metrics
        params: number of model parameters
        flops: model computational complexity
        spend_time: prediction time
    """
    set_random_seed(seed)

    # Load data
    DATA = preprocess_data(
        args.dataset,
        smoother=args.smooth_func,
        missing_rate=args.missing_rate,
        noise_level=args.noise_rate,
        subset="set-a",
    )
    TRAIN_SET, VAL_SET, TEST_SET, META_SET = split_dataset(DATA)

    class_weight = get_class_weight(TRAIN_SET["y"], args)

    # If Optuna hyperparameter tuning, get hyperparameters from trial
    if trial is not None:
        # Get hyperparameters from trial
        args.d_model = trial.suggest_categorical("d_model", [16, 32, 64, 96])
        args.n_hidden = trial.suggest_categorical("n_hidden", [16, 32, 64, 96])
        args.n_layers = trial.suggest_categorical("n_layers", [1, 2, 3])
        args.n_heads = trial.suggest_categorical("n_heads", [1, 2, 4])
        args.dropout = trial.suggest_categorical(
            "dropout", [0.0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7]
        )
        args.weight_decay = trial.suggest_categorical(
            "weight_decay", [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
        )
        args.optimizer = trial.suggest_categorical(
            "optimizer", ["adam", "adamw", "sgd"]
        )
        args.scheduler = trial.suggest_categorical(
            "scheduler", ["step", "none", "cosine", "warmup_cosine", "linear"]
        )
        args.mamba_layers = trial.suggest_categorical("mamba_layers", [1, 2, 3, 4])
        args.label_smoothing = trial.suggest_categorical(
            "label_smoothing", [0.0, 0.05, 0.1, 0.15, 0.2]
        )
        args.l2_reg = trial.suggest_categorical(
            "l2_reg", [0.0, 0.001, 0.005, 0.01, 0.05]
        )
        args.noise_level = trial.suggest_categorical("noise_level", [0.0])
        args.class_weight = trial.suggest_categorical("class_weight", [True, False])
        args.lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2])
        args.batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])

        # Reduce epochs and patience to speed up hyperparameter tuning
        args.epochs = min(args.epochs, 50)
        args.patience = min(args.patience, 10)

        # Output current Trial parameter combination
        logger.info(
            f"======================== Trial #{trial.number} parameters ========================"
        )
        logger.info(f"d_model: {args.d_model}")
        logger.info(f"n_hidden: {args.n_hidden}")
        logger.info(f"n_layers: {args.n_layers}")
        logger.info(f"n_heads: {args.n_heads}")
        logger.info(f"bias: {args.bias}")
        logger.info(f"activate: {args.activate}")
        logger.info(f"dropout: {args.dropout}")
        logger.info(f"mamba_layers: {args.mamba_layers}")
        logger.info(f"label_smoothing: {args.label_smoothing}")
        logger.info(f"l2_reg: {args.l2_reg}")
        logger.info(f"feature_dropout: {args.feature_dropout}")
        logger.info(f"noise_level: {args.noise_level}")
        logger.info(f"class_weight: {args.class_weight}")
        logger.info(f"lr: {args.lr}")
        logger.info(f"batch_size: {args.batch_size}")
        logger.info(f"weight_decay: {args.weight_decay}")
        logger.info(f"optimizer: {args.optimizer}")
        logger.info(f"scheduler: {args.scheduler}")
        logger.info(f"epochs: {args.epochs}")
        logger.info(f"patience: {args.patience}")
        logger.info(f"================================================================")

    # Define optimizer
    optimizer = get_optimizer(
        args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler=choose_scheduler(args),
    )

    # Define model
    model = ABCG(
        n_features=META_SET["n_features"],
        n_steps=META_SET["n_steps"],
        n_classes=META_SET["n_classes"],
        d_model=args.d_model,
        n_hidden=args.n_hidden,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        kernel_size=args.kernel_size,
        stride=args.stride,
        groups=args.groups,
        bias=args.bias,
        activate=args.activate,
        dropout=args.dropout,
        mamba_layers=args.mamba_layers,
        is_ca=args.is_ca,
        is_gated=args.is_gated,
        time_activate=args.time_activate,
        cnn_type=args.cnn_type,
        fusion_type=args.fusion_type,
        smooth_func=args.smooth_func,
        static_dim=META_SET["static_dim"],
        time_feature=args.time_feature,
        class_weight=class_weight,
        label_smoothing=args.label_smoothing,
        l2_reg=args.l2_reg,
        feature_dropout=args.feature_dropout,
        noise_level=args.noise_level,
        encoder_type=args.encoder_type,
        t_embedding_type=args.t_embedding_type,
        gate_type=args.gate_type,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        optimizer=optimizer,
        num_workers=args.num_workers,
        device=args.device,
        saving_path=os.path.join(args.saving_path, "logs"),
        model_saving_strategy="best",
        verbose=True,
    )

    # Train model
    model.fit(TRAIN_SET, VAL_SET)

    # Evaluate model
    import time

    start_time = time.time()
    predictions = model.classify(TEST_SET)
    end_time = time.time()
    spend_time = end_time - start_time

    # Calculate metrics
    metrics = calc_binary_classification_metrics(predictions, TEST_SET["y"])

    # Get model parameters and FLOPs
    params, flops = model.params, model.flops

    return metrics, params, flops, spend_time
