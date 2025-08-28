"""ALNN-GRU hyperparameter search module"""

import os
import json
from datetime import datetime
import optuna
import numpy as np
from optuna.trial import Trial
from pyists.classification import ALNN_GRU
from pyists.data.dataset.utils.split import split_dataset
from pyists.experiments.classification.data_process import ExperimentDataProcess
from pyists.experiments.utils.weight import get_class_weight
from pyists.experiments.utils.scheduler import choose_scheduler
from pyists.optim.utils import get_optimizer
from pyists.utils.logging import logger
from pyists.utils.metrics import calc_binary_classification_metrics
from pyists.utils.random import set_random_seed


def train_with_trial(args, seed=42, trial=None):
    """
    Train ALNN-GRU model with trial parameters

    Args:
        args: parameter namespace
        seed: random seed
        trial: Optuna trial object, used for hyperparameter optimization

    Returns:
        metrics: evaluation metrics
        params: number of model parameters
        flops: model computational complexity
        spend_time: prediction time
    """
    set_random_seed(seed)

    # Load data
    data_process = ExperimentDataProcess(
        args.dataset,
        missing_rate=args.missing_rate,
        noise_rate=args.noise_rate,
        subset="set-a",
    )
    DATA = data_process.get_data()
    TRAIN_SET, VAL_SET, TEST_SET, META_SET = split_dataset(DATA)

    class_weight = get_class_weight(TRAIN_SET["y"], args)

    # If Optuna hyperparameter tuning, get hyperparameters from trial
    if trial is not None:
        # Get hyperparameters from trial
        args.max_time = trial.suggest_categorical("max_time", [1.0, 12.0, 24.0])
        # args.max_time = trial.suggest_categorical("max_time", [12.0, 24.0])
        args.type_distance = trial.suggest_categorical(
            "type_distance", ["abs", "squared"]
        )
        args.init_time = trial.suggest_categorical("init_time", [0.0, 0.1, 0.2, 0.3])
        args.time_interval = trial.suggest_categorical("time_interval", [0.1, 0.01, 1.0])
        args.gru_unit = trial.suggest_categorical("gru_unit", [64, 96, 128, 256])
        args.gru_dropout = trial.suggest_categorical(
            "gru_dropout", [0.0, 0.1, 0.2, 0.3]
        )
        args.pseudo_latent_dropout = trial.suggest_categorical(
            "pseudo_latent_dropout", [0.0, 0.1, 0.2, 0.3, 0.4]
        )
        args.lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2])
        args.batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
        args.optimizer = trial.suggest_categorical(
            "optimizer", ["adam", "adamw", "sgd"]
        )
        args.weight_decay = trial.suggest_categorical(
            "weight_decay", [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
        )
        args.scheduler = trial.suggest_categorical(
            "scheduler", ["step", "none", "cosine", "warmup_cosine"]
        )
        args.class_weight = trial.suggest_categorical("class_weight", [False, True])

        # Reduce epochs and patience to speed up hyperparameter tuning
        args.epochs = min(args.epochs, 100)
        args.patience = min(args.patience, 10)

        # Output current Trial parameter combination
        logger.info(
            f"======================== Trial #{trial.number} parameters ========================"
        )
        logger.info(f"max_time: {args.max_time}")
        logger.info(f"init_time: {args.init_time}")
        logger.info(f"time_interval: {args.time_interval}")
        logger.info(f"type_distance: {args.type_distance}")
        logger.info(f"gru_unit: {args.gru_unit}")
        logger.info(f"gru_dropout: {args.gru_dropout}")
        logger.info(f"pseudo_latent_dropout: {args.pseudo_latent_dropout}")
        logger.info(f"lr: {args.lr}")
        logger.info(f"batch_size: {args.batch_size}")
        logger.info(f"epochs: {args.epochs}")
        logger.info(f"patience: {args.patience}")
        logger.info(f"optimizer: {args.optimizer}")
        logger.info(f"weight_decay: {args.weight_decay}")
        logger.info(f"scheduler: {args.scheduler}")
        logger.info(f"class_weight: {args.class_weight}")

        logger.info(f"================================================================")

    # Define optimizer
    optimizer = get_optimizer(
        args.optimizer,
        lr=args.lr,
        lr_scheduler=choose_scheduler(args),
        weight_decay=args.weight_decay,
    )

    # Define model
    model = ALNN_GRU(
        n_steps=META_SET["n_steps"],
        n_features=META_SET["n_features"],
        n_classes=META_SET["n_classes"],
        max_time=args.max_time,
        init_time=args.init_time,
        time_interval=args.time_interval,
        type_distance=args.type_distance,
        gru_unit=args.gru_unit,
        gru_dropout=args.gru_dropout,
        pseudo_latent_dropout=args.pseudo_latent_dropout,
        static_dim=META_SET.get("static_dim", 0),
        class_weight=class_weight,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        optimizer=optimizer,
        num_workers=args.num_workers,
        device=args.device,
        saving_path=os.path.join(args.saving_path, "logs"),
        model_saving_strategy=args.model_saving_strategy,
        verbose=args.verbose,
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
