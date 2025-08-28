"""GRU hyperparameter search module"""

import os
import torch
from pyists.classification import RNN
from pyists.data.dataset.utils.split import split_dataset
from pyists.experiments.classification.data_process import ExperimentDataProcess
from pyists.experiments.utils.weight import get_class_weight
from pyists.optim.utils import get_optimizer
from pyists.experiments.utils.scheduler import choose_scheduler
from pyists.utils.metrics import calc_binary_classification_metrics
from pyists.utils.random import set_random_seed


def train_with_trial(args, seed=42, trial=None):
    """
    Train GRU model with trial parameters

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

    # if trial is provided, use trial suggested parameters
    if trial is not None:
        # hyperparameter search range
        d_hidden = trial.suggest_categorical("d_hidden", [32, 64, 128])
        n_layers = trial.suggest_categorical("n_layers", [1, 2, 3])
        dropout = trial.suggest_float("dropout", 0.0, 0.5, step=0.05)
        bidirectional = trial.suggest_categorical("bidirectional", [True, False])
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
        lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2])
        optimizer_name = trial.suggest_categorical(
            "optimizer", ["adam", "sgd", "adamw"]
        )
        scheduler_name = trial.suggest_categorical(
            "scheduler", ["linear", "cosine", "step", "none"]
        )
        weight_decay = trial.suggest_categorical(
            "weight_decay", [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
        )
        class_weight = trial.suggest_categorical("class_weight", [True, False])

        # update parameters in args
        args.d_hidden = d_hidden
        args.n_layers = n_layers
        args.dropout = dropout
        args.bidirectional = bidirectional
        args.batch_size = batch_size
        args.lr = lr
        args.optimizer = optimizer_name
        args.scheduler = scheduler_name
        args.weight_decay = weight_decay
        args.class_weight = class_weight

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

    # Define optimizer
    optimizer = get_optimizer(
        args.optimizer,
        lr=args.lr,
        lr_scheduler=choose_scheduler(args),
        weight_decay=args.weight_decay,
    )

    # Define model
    model = RNN(
        n_features=META_SET["n_features"],
        d_hidden=args.d_hidden,
        n_classes=len(torch.unique(torch.tensor(TRAIN_SET["y"]))),
        n_layers=args.n_layers,
        batch_first=args.batch_first,
        bias=args.bias,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        rnn_mode="gru",
        static_dim=META_SET["static_dim"],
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

    metrics = calc_binary_classification_metrics(predictions, TEST_SET["y"])

    # Get model parameters and FLOPs
    params, flops = model.params, model.flops

    return metrics, params, flops, spend_time
