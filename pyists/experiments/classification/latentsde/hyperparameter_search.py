"""LatentSDE hyperparameter search module"""

import os

from pyists.classification import LatentSDE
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
    Train LatentSDE model with trial parameters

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
        args.n_hidden = trial.suggest_categorical("n_hidden", [32, 64, 128])
        args.dropout = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3, 0.5])
        args.method = trial.suggest_categorical(
            "method",
            [
                "euler",
            ],
        )
        args.dt = trial.suggest_categorical("dt", [1e-2, 1e-3, 1e-4])
        args.kl_weight = trial.suggest_categorical("kl_weight", [0.01, 0.1, 1.0])
        args.recon_weight = trial.suggest_categorical("recon_weight", [0.01, 0.1, 1.0])

        args.hidden_hidden_channels = trial.suggest_categorical(
            "hidden_hidden_channels", [32, 64, 128]
        )
        args.num_hidden_layers = trial.suggest_categorical(
            "num_hidden_layers", [1, 2, 3]
        )
        args.interpolation = trial.suggest_categorical(
            "interpolation", ["linear", "cubic"]
        )
        args.lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3])
        args.batch_size = trial.suggest_categorical("batch_size", [256, 512, 1024])
        args.weight_decay = trial.suggest_categorical(
            "weight_decay", [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
        )
        args.optimizer = trial.suggest_categorical(
            "optimizer", ["Adam", "AdamW", "SGD"]
        )
        args.scheduler = trial.suggest_categorical(
            "scheduler", ["none", "cosine", "warmup_cosine"]
        )
        args.class_weight = trial.suggest_categorical("class_weight", [True, False])

        # Reduce epochs and patience to speed up hyperparameter tuning
        args.epochs = min(args.epochs, 50)
        args.patience = min(args.patience, 10)

        # Output current Trial parameter combination
        logger.info(
                f"======================== Trial #{trial.number} parameters ========================"
        )
        logger.info(f"n_hidden: {args.n_hidden}")
        logger.info(f"dropout: {args.dropout}")
        logger.info(f"method: {args.method}")
        logger.info(f"dt: {args.dt}")
        logger.info(f"kl_weight: {args.kl_weight}")
        logger.info(f"recon_weight: {args.recon_weight}")
        logger.info(f"hidden_hidden_channels: {args.hidden_hidden_channels}")
        logger.info(f"num_hidden_layers: {args.num_hidden_layers}")
        logger.info(f"interpolation: {args.interpolation}")
        logger.info(f"lr: {args.lr}")
        logger.info(f"batch_size: {args.batch_size}")
        logger.info(f"weight_decay: {args.weight_decay}")
        logger.info(f"optimizer: {args.optimizer}")
        logger.info(f"scheduler: {args.scheduler}")
        logger.info(f"epochs: {args.epochs}")
        logger.info(f"patience: {args.patience}")
        logger.info(f"class_weight: {args.class_weight}")
        logger.info(f"================================================================")

    # Define optimizer
    optimizer = get_optimizer(
        args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler=choose_scheduler(args),
    )

    # Define model
    # Define model
    model = LatentSDE(
        n_features=DATA["n_features"],
        n_hidden=args.n_hidden,
        n_classes=META_SET["n_classes"],
        interpolation=args.interpolation,
        hidden_hidden_channels=args.hidden_hidden_channels,
        num_hidden_layers=args.num_hidden_layers,
        static_dim=args.static_dim,
        uniform_sampling=args.uniform_sampling,
        class_weight=class_weight,
        dropout=args.dropout,
        kl_weight=args.kl_weight,
        recon_weight=args.recon_weight,
        dt=args.dt,
        method=args.method,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        optimizer=optimizer,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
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
