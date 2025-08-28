"""Dual Dynamics hyperparameter search module"""

import os
from pyists.classification import DualDynamics
from pyists.data.dataset.utils.split import split_dataset
from pyists.experiments.classification.data_process import ExperimentDataProcess
from pyists.experiments.utils.weight import get_class_weight
from pyists.optim.utils import get_optimizer
from pyists.experiments.utils.scheduler import choose_scheduler
from pyists.utils.logging import logger
from pyists.utils.metrics import calc_binary_classification_metrics
from pyists.utils.random import set_random_seed


def train_with_trial(args, seed=42, trial=None):
    """
    Train Dual Dynamics model with trial parameters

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
        args.hidden_channels = trial.suggest_categorical(
            "hidden_channels", [32, 64, 128]
        )
        args.num_hidden_layers = trial.suggest_categorical(
            "num_hidden_layers", [1, 2, 3]
        )
        args.input_option = trial.suggest_categorical("input_option", ["x", "y", "z"])
        args.flow_option = trial.suggest_categorical(
            "flow_option", ["n", "r", "g", "c"]
        )
        args.lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3])
        args.batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
        args.weight_decay = trial.suggest_categorical(
            "weight_decay", [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
        )
        args.optimizer = trial.suggest_categorical(
            "optimizer", ["adam", "adamw", "sgd"]
        )
        args.scheduler = trial.suggest_categorical(
            "scheduler", ["step", "cosine", "none", "warmup_cosine", "linear"]
        )
        args.class_weight = trial.suggest_categorical("class_weight", [False, True])

        # Reduce epochs and patience to speed up hyperparameter tuning
        args.epochs = min(args.epochs, 50)
        args.patience = min(args.patience, 10)

        # Output current Trial parameter combination
        logger.info(
            f"======================== Trial #{trial.number} parameters ========================"
        )
        logger.info(f"hidden_channels: {args.hidden_channels}")
        logger.info(f"num_hidden_layers: {args.num_hidden_layers}")
        logger.info(f"input_option: {args.input_option}")
        logger.info(f"flow_option: {args.flow_option}")
        logger.info(f"lr: {args.lr}")
        logger.info(f"batch_size: {args.batch_size}")
        logger.info(f"weight_decay: {args.weight_decay}")
        logger.info(f"optimizer: {args.optimizer}")
        logger.info(f"scheduler: {args.scheduler}")
        logger.info(f"class_weight: {args.class_weight}")
        logger.info(f"epochs: {args.epochs}")
        logger.info(f"patience: {args.patience}")
        logger.info(f"================================================================")

    # Define optimizer
    optimizer = get_optimizer(
        args.optimizer,
        lr=args.lr,
        lr_scheduler=choose_scheduler(args),
        weight_decay=args.weight_decay,
    )

    # Define model
    model = DualDynamics(
        input_channels=DATA["n_features"] + 1,
        n_classes=META_SET["n_classes"],
        hidden_channels=args.hidden_channels,
        num_hidden_layers=args.num_hidden_layers,
        input_option=args.input_option,
        output_channels=DATA["n_features"] + 1,
        flow_option=args.flow_option,
        static_dim=META_SET["static_dim"],
        class_weight=class_weight,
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
