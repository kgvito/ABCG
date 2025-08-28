"""SeFT hyperparameter search module"""

import os

from pyists.classification import SeFT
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
    Train SeFT model with trial parameters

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
        # Use predefined reasonable architecture combinations to avoid dimension mismatch issues
        # latent_width = n_heads * dot_prod_dim, keep phi_width <= latent_width for compatibility
        architecture_configs = [
            # Small configuration (latent_width = 32, 64, 64)
            {"n_heads": 1, "dot_prod_dim": 32, "phi_width": 32, "psi_width": 32},    # latent_width=32
            {"n_heads": 1, "dot_prod_dim": 64, "phi_width": 64, "psi_width": 64},    # latent_width=64
            {"n_heads": 2, "dot_prod_dim": 32, "phi_width": 64, "psi_width": 64},    # latent_width=64
            # Medium configuration (latent_width = 128, 128, 256)
            {"n_heads": 2, "dot_prod_dim": 64, "phi_width": 128, "psi_width": 128},  # latent_width=128
            {"n_heads": 4, "dot_prod_dim": 32, "phi_width": 128, "psi_width": 128},  # latent_width=128
            {"n_heads": 4, "dot_prod_dim": 64, "phi_width": 128, "psi_width": 128},  # latent_width=256, conservative setting phi_width=128
            # Large configuration (latent_width = 256, 512)
            {"n_heads": 2, "dot_prod_dim": 128, "phi_width": 128, "psi_width": 128}, # latent_width=256, conservative setting
            {"n_heads": 4, "dot_prod_dim": 128, "phi_width": 128, "psi_width": 128}, # latent_width=512, conservative setting
        ]
        
        # Select an architecture configuration
        arch_config = trial.suggest_categorical("architecture", list(range(len(architecture_configs))))
        selected_config = architecture_configs[arch_config]
        
        # Apply the selected architecture configuration
        args.n_heads = selected_config["n_heads"]
        args.dot_prod_dim = selected_config["dot_prod_dim"] 
        args.phi_width = selected_config["phi_width"]
        args.psi_width = selected_config["psi_width"]
        
        # Other independent hyperparameters
        args.n_phi_layers = trial.suggest_categorical("n_phi_layers", [1, 2, 3])
        args.n_psi_layers = trial.suggest_categorical("n_psi_layers", [1, 2, 3])
        
        args.max_timescale = trial.suggest_categorical(
            "max_timescale", [1000, 2000, 3000]
        )
        args.n_positional_dims = trial.suggest_categorical(
                "n_positional_dims", [2, 4]  # must be even
        )
        args.output_dims = trial.suggest_categorical("output_dims", [16, 32, 64, 128])
        
        # Verify the reasonableness of the hyperparameter combination
        latent_width = args.n_heads * args.dot_prod_dim
        logger.info(f"Calculated latent_width: {latent_width} = {args.n_heads} * {args.dot_prod_dim}")
        
        # Ensure the relationship between phi_width and latent_width is reasonable, avoid dimension issues
        if args.phi_width > latent_width:
            logger.warning(f"phi_width ({args.phi_width}) > latent_width ({latent_width}), may cause dimension issues")
            # Adjust phi_width to ensure it does not exceed latent_width
            suitable_phi_widths = [w for w in [16, 32, 64, 128] if w <= latent_width]
            if suitable_phi_widths:
                args.phi_width = max(suitable_phi_widths)
                logger.info(f"Adjust phi_width to: {args.phi_width}")
        
        # Ensure psi_width is also reasonable
        if args.psi_width > latent_width:
            suitable_psi_widths = [w for w in [16, 32, 64, 128] if w <= latent_width]
            if suitable_psi_widths:
                args.psi_width = max(suitable_psi_widths)
                logger.info(f"Adjust psi_width to: {args.psi_width}")

        args.lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3, 5e-3])
        args.batch_size = trial.suggest_categorical(
            "batch_size", [16, 32, 64, 128, 256]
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
        args.class_weight = trial.suggest_categorical("class_weight", [True, False])

        # Reduce epochs and patience to speed up hyperparameter tuning
        args.epochs = min(args.epochs, 50)
        args.patience = min(args.patience, 10)

        # Output current Trial parameter combination
        logger.info(
            f"======================== Trial #{trial.number} parameters ========================"
        )
        logger.info(f"n_phi_layers: {args.n_phi_layers}")
        logger.info(f"phi_width: {args.phi_width}")
        logger.info(f"n_psi_layers: {args.n_psi_layers}")
        logger.info(f"psi_width: {args.psi_width}")
        logger.info(f"dot_prod_dim: {args.dot_prod_dim}")
        logger.info(f"n_heads: {args.n_heads}")
        logger.info(f"max_timescale: {args.max_timescale}")
        logger.info(f"n_positional_dims: {args.n_positional_dims}")
        logger.info(f"output_dims: {args.output_dims}")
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
    model = SeFT(
        n_classes=META_SET["n_classes"],
        output_dims=args.output_dims,
        n_features=META_SET["n_features"],
        n_phi_layers=args.n_phi_layers,
        phi_width=args.phi_width,
        n_psi_layers=args.n_psi_layers,
        psi_width=args.psi_width,
        dot_prod_dim=args.dot_prod_dim,
        n_heads=args.n_heads,
        max_timescale=args.max_timescale,
        n_positional_dims=args.n_positional_dims,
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

    # Calculate metrics
    metrics = calc_binary_classification_metrics(predictions, TEST_SET["y"])

    # Get model parameters and FLOPs
    params, flops = model.params, model.flops

    return metrics, params, flops, spend_time
