"""MTAN hyperparameter search module"""

import torch
import os
from pyists.classification import MtanClassifier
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
    Train MTAN model with trial parameters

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
        args.latent_dim = trial.suggest_categorical("latent_dim", [16, 32, 64, 96, 128])
        args.rec_hidden = trial.suggest_categorical(
            "rec_hidden", [32, 64, 128, 192, 256]
        )
        args.gen_hidden = trial.suggest_categorical(
            "gen_hidden", [32, 64, 128, 192, 256]
        )
        args.n_heads = trial.suggest_categorical("n_heads", [1, 2, 4, 8])
        args.embed_time = trial.suggest_categorical("embed_time", [16, 32, 64, 96, 128])
        args.k_iwae = trial.suggest_categorical("k_iwae", [1, 3, 5, 10])
        args.alpha = trial.suggest_categorical("alpha", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
        args.dropout = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3, 0.5])
        args.learn_emb = trial.suggest_categorical("learn_emb", [True, False])
        args.lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3])
        args.batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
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
        logger.info(f"latent_dim: {args.latent_dim}")
        logger.info(f"rec_hidden: {args.rec_hidden}")
        logger.info(f"gen_hidden: {args.gen_hidden}")
        logger.info(f"n_heads: {args.n_heads}")
        logger.info(f"embed_time: {args.embed_time}")
        logger.info(f"k_iwae: {args.k_iwae}")
        logger.info(f"alpha: {args.alpha}")
        logger.info(f"dropout: {args.dropout}")
        logger.info(f"learn_emb: {args.learn_emb}")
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

    model = MtanClassifier(
        n_features=META_SET["n_features"],
        n_classes=META_SET["n_classes"],
        query=torch.linspace(0, 1.0, 128),
        rec_hidden=args.rec_hidden,
        n_heads=args.n_heads,
        embed_time=args.embed_time,
        learn_emb=args.learn_emb,
        alpha=args.alpha,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        optimizer=optimizer,
        num_workers=args.num_workers,
        device=args.device,
        saving_path=os.path.join(args.saving_path, "logs"),
        model_saving_strategy=args.model_saving_strategy,
        verbose=args.verbose,
        dropout=args.dropout,
        k_iwae=args.k_iwae,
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
