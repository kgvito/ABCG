"""Warpformer hyperparameter search module"""

import os

from pyists.classification import Warpformer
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
    Train Warpformer model with trial parameters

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
        args.n_layers = trial.suggest_categorical("n_layers", [1, 2, 3])
        args.d_model = trial.suggest_categorical("d_model", [32, 64])
        args.n_hidden = trial.suggest_categorical("n_hidden", [32, 64])
        args.n_head = trial.suggest_categorical("n_head", [1, 2, 4])
        args.d_k = trial.suggest_categorical("d_k", [32, 64])
        args.d_v = trial.suggest_categorical("d_v", [32, 64])
        args.dropout = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3, 0.5])
        args.warp_num = trial.suggest_categorical(
            "warp_num", ["0_0.2_1", "0_0.2_1.2", "0_1"]
        )
        args.lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3])
        args.batch_size = trial.suggest_categorical("batch_size", [32, 64])
        args.weight_decay = trial.suggest_categorical(
            "weight_decay", [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
        )
        args.optimizer = trial.suggest_categorical(
            "optimizer", ["adam", "adamw", "sgd"]
        )
        args.scheduler = trial.suggest_categorical(
            "scheduler", ["step", "none", "cosine", "warmup_cosine", "linear"]
        )

        # Reduce epochs and patience to speed up hyperparameter tuning
        args.epochs = min(args.epochs, 50)
        args.patience = min(args.patience, 10)

        # Output current Trial parameter combination
        logger.info(
                f"======================== Trial #{trial.number} parameters ========================"
        )
        logger.info(f"n_layers: {args.n_layers}")
        logger.info(f"d_model: {args.d_model}")
        logger.info(f"n_hidden: {args.n_hidden}")
        logger.info(f"n_head: {args.n_head}")
        logger.info(f"d_k: {args.d_k}")
        logger.info(f"d_v: {args.d_v}")
        logger.info(f"dropout: {args.dropout}")
        logger.info(f"warp_num: {args.warp_num}")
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
    model = Warpformer(
        n_features=META_SET["n_features"],
        n_classes=META_SET["n_classes"],
        n_hidden=args.n_hidden,
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_head=args.n_head,
        d_k=args.d_k,
        d_v=args.d_v,
        dropout=args.dropout,
        class_weight=class_weight,
        static_dim=META_SET["static_dim"],
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        num_workers=args.num_workers,
        optimizer=optimizer,
        saving_path=os.path.join(args.saving_path, "logs"),
        model_saving_strategy=args.model_saving_strategy,
        verbose=args.verbose,
        task=args.task,
        warp_num=args.warp_num,
        median_len=args.median_len,
        full_attn=args.full_attn,
        hourly=args.hourly,
        remove_rep=args.remove_rep,
        input_only=args.input_only,
        dec_only=args.dec_only,
        warpfunc=args.warpfunc,
        warpact=args.warpact,
        nonneg_trans=args.nonneg_trans,
        only_down=args.only_down,
        device=args.device,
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
