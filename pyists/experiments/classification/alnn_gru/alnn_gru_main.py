"""
Main script for training and evaluating the ALNN-GRU model.
"""

import argparse
import os
import time
import sys

sys.path.append(os.path.dirname(__file__).split("pyists")[0])
from pyists.classification import ALNN_GRU
from pyists.data.dataset.utils.split import split_dataset
from pyists.experiments.classification.data_process import ExperimentDataProcess
from pyists.experiments.utils.parser import parse_config_file
from pyists.experiments.utils.weight import get_class_weight
from pyists.experiments.utils.scheduler import choose_scheduler
from pyists.optim.utils import get_optimizer
from pyists.utils.logging import logger
from pyists.utils.metrics import calc_binary_classification_metrics
from pyists.utils.random import set_random_seed
from pyists.experiments.utils import cross_validation_classification


def parse_args(config: dict = None, config_file: str = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser("ALNN-GRU")
    # Load yaml configuration
    if config_file is not None:
        config = parse_config_file(config_file)
    else:
        config = {}  # ensure config is not None

    # Dataset parameters
    parser.add_argument("--dataset", type=str, default=config.get("dataset"))
    parser.add_argument(
        "--missing_rate", type=float, default=config.get("missing_rate")
    )
    parser.add_argument("--noise_rate", type=float, default=config.get("noise_rate"))

    # Model parameters
    parser.add_argument("--model", type=str, default="ALNN_GRU")
    parser.add_argument("--max_time", type=float, default=config.get("max_time"))
    parser.add_argument("--init_time", type=float, default=config.get("init_time"))
    parser.add_argument(
        "--time_interval", type=float, default=config.get("time_interval")
    )
    parser.add_argument(
        "--type_distance", type=str, default=config.get("type_distance")
    )
    parser.add_argument("--gru_unit", type=int, default=config.get("gru_unit"))
    parser.add_argument("--gru_dropout", type=float, default=config.get("gru_dropout"))
    parser.add_argument(
        "--pseudo_latent_dropout",
        type=float,
        default=config.get("pseudo_latent_dropout"),
    )

    # Training parameters
    parser.add_argument("--batch_size", type=int, default=config.get("batch_size"))
    parser.add_argument("--epochs", type=int, default=config.get("epochs"))
    parser.add_argument("--patience", type=int, default=config.get("patience"))
    parser.add_argument("--optimizer", type=str, default=config.get("optimizer"))
    parser.add_argument("--lr", type=float, default=config.get("lr"))
    parser.add_argument("--num_workers", type=int, default=config.get("num_workers"))
    parser.add_argument("--device", type=str, default=config.get("device"))
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--scheduler", type=str, default=config.get("scheduler"))
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument(
        "--weight_decay", type=float, default=config.get("weight_decay")
    )

    # Save parameters
    parser.add_argument("--saving_path", type=str, default=config.get("saving_path"))
    parser.add_argument(
        "--model_save_name", type=str, default=config.get("model_save_name")
    )
    parser.add_argument(
        "--model_saving_strategy", type=str, default=config.get("model_saving_strategy")
    )

    # Optuna hyperparameter search parameters
    parser.add_argument(
        "--use_optuna", action="store_true", default=config.get("use_optuna", False)
    )
    parser.add_argument(
        "--optuna_n_trials", type=int, default=config.get("optuna_n_trials", 50)
    )
    parser.add_argument(
        "--optuna_timeout", type=int, default=config.get("optuna_timeout", 86400)
    )
    parser.add_argument(
        "--optuna_study_name",
        type=str,
        default=config.get("optuna_study_name", "alnn_gru_optimization"),
    )
    parser.add_argument(
        "--optuna_direction",
        type=str,
        default=config.get("optuna_direction", "maximize"),
    )
    parser.add_argument(
        "--optuna_metric", type=str, default=config.get("optuna_metric", "accuracy")
    )

    args, _ = parser.parse_known_args()
    return args


def train(args=None, seed=42):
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

    # Step 4: Evaluate the Model on Test Set
    start_time = time.time()
    predictions = model.classify(TEST_SET)
    end_time = time.time()
    spend_time = end_time - start_time
    print(f"Prediction time: {spend_time:.2f}s")

    # Step 5: Calculate Metrics
    metrics = calc_binary_classification_metrics(predictions, TEST_SET["y"])
    print(
        f'ALNN-GRU ROC_AUC: {metrics["roc_auc"]}, '
        f'PR_AUC: {metrics["pr_auc"]}, '
        f'F1: {metrics["f1"]}, '
        f'Precision: {metrics["precision"]}, '
        f'Recall: {metrics["recall"]}, '
        f'Accuracy: {metrics["accuracy"]}, '
    )

    # Step 6: Calculate FLOPs and Parameters
    params, flops = model.params, model.flops

    # Step 7: Save the Trained Model and Metrics
    assert os.path.exists(args.saving_path), f"file {args.saving_path} does not exist"

    # save the trained model into file, and check if the path exists
    saved_model_path = os.path.join(
        args.saving_path, f"{args.model}_{args.dataset}.pyists"
    )
    if ".pyists" not in saved_model_path:
        saved_model_path += ".pyists"
    model.save(str(saved_model_path), overwrite=True)

    return metrics, params, flops, spend_time


def main(args=None, config_file=None):
    if args is None:
        args = parse_args(config_file=config_file)
    root_path = os.path.dirname(os.path.abspath(__file__)).split("pyists")[0]
    save_path = os.path.join(
        root_path,
        "pyists",
        "experiments",
        "classification",
        args.saving_path,
        args.model,
        args.dataset,
    )

    args.saving_path = os.path.join(
        save_path, "m" + str(args.missing_rate), "n" + str(args.noise_rate)
    )

    # if using Optuna for hyperparameter search
    if args.use_optuna:
        from pyists.experiments.classification.parameters_search import (
            run_optuna_optimization,
        )
        from .hyperparameter_search import train_with_trial

        best_params, best_value = run_optuna_optimization(
            args=args, train_with_trial=train_with_trial
        )
        logger.info(f"Optuna optimization completed, best {args.optuna_metric} value: {best_value}")
        logger.info(f"Best parameters: {best_params}")

        # Update args with best parameters
        for key, value in best_params.items():
            if hasattr(args, key):
                setattr(args, key, value)

        # use the best parameters to run a complete cross-validation
        logger.info("Using best parameters to run a complete cross-validation...")
        cross_validation_classification(train, args=args)
    else:
        # do not use Optuna, run cross-validation directly
        cross_validation_classification(train, args=args)


if __name__ == "__main__":
    # Get current folder path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parameters_file = os.path.join(current_dir, "parameters.yml")
    main(config_file=parameters_file)
