"""IVP-VAE hyperparameter search module"""

import os

from pyists.classification import IVPVAE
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
    Train IVP-VAE model with trial parameters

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
        # model specific parameters
        args.n_layers = trial.suggest_categorical("n_layers", [1, 2, 3])
        args.ref_points = trial.suggest_categorical("ref_points", [16, 32, 64, 128])
        args.hours_look_ahead = trial.suggest_categorical(
            "hours_look_ahead", [1, 2, 4, 6, 12, 24]
        )
        args.hid = trial.suggest_categorical("hid", [32, 64, 128])

        # general training parameters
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
        args.class_weight = trial.suggest_categorical("class_weight", [True, False])

        # Reduce epochs and patience to speed up hyperparameter tuning
        args.epochs = min(args.epochs, 50)
        args.patience = min(args.patience, 10)

        # Output current Trial parameter combination
        logger.info(
            f"======================== Trial #{trial.number} parameters ========================"
        )
        logger.info(f"n_layers: {args.n_layers}")
        logger.info(f"ref_points: {args.ref_points}")
        logger.info(f"hours_look_ahead: {args.hours_look_ahead}")
        logger.info(f"hid: {args.hid}")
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
        weight_decay=args.weight_decay,
        lr_scheduler=choose_scheduler(args),
    )

    # Define model
    model = IVPVAE(
        variable_num=DATA["n_features"],
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        odenet=args.odenet,
        activation=args.activation,
        final_activation=args.final_activation,
        ode_solver=args.ode_solver,
        solver_step=args.solver_step,
        atol=args.atol,
        rtol=args.rtol,
        flow_layers=args.flow_layers,
        time_net=args.time_net,
        time_hidden_dim=args.time_hidden_dim,
        n_classes=META_SET["n_classes"],
        obsrv_std=args.obsrv_std,
        prior_mu=args.prior_mu,
        prior_std=args.prior_std,
        extrap_full=args.extrap_full,
        combine_methods=args.combine_methods,
        norm=args.norm,
        kl_coef=args.kl_coef,
        ratio_zz=args.ratio_zz,
        ivp_solver=args.ivp_solver,
        classifier_input=args.classifier_input,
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
