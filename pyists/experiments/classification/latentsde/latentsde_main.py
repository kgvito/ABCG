#!/usr/bin/env python3
"""
LatentSDE Classification Experiment Script
"""
import argparse
import os
import time
import sys

sys.path.append(os.path.dirname(__file__).split("pyists")[0])
from pyists.classification.latentsde import LatentSDE
from pyists.data.dataset.utils.split import split_dataset
from pyists.experiments.classification.data_process import ExperimentDataProcess
from pyists.experiments.utils.parser import parse_config_file
from pyists.experiments.utils.weight import get_class_weight
from pyists.experiments.utils.scheduler import choose_scheduler
from pyists.optim.utils import get_optimizer
from pyists.utils.metrics import calc_binary_classification_metrics
from pyists.utils.random import set_random_seed
from pyists.experiments.utils import cross_validation_classification


def parse_args(config: dict = None, config_file: str = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser("LatentSDE")
    # Load yaml configuration
    if config_file is not None:
        config = parse_config_file(config_file)

    # Dataset parameters
    parser.add_argument("--dataset", type=str, default=config.get("dataset_name"))
    parser.add_argument(
        "--missing_rate", type=float, default=config.get("missing_rate")
    )
    parser.add_argument("--noise_rate", type=float, default=config.get("noise_rate"))

    # Model parameters
    parser.add_argument("--model", type=str, default="latentsde")
    parser.add_argument("--n_hidden", type=int, default=config.get("n_hidden"))
    parser.add_argument(
        "--hidden_hidden_channels",
        type=int,
        default=config.get("hidden_hidden_channels", 64),
    )
    parser.add_argument(
        "--num_hidden_layers", type=int, default=config.get("num_hidden_layers", 2)
    )
    parser.add_argument(
        "--interpolation", type=str, default=config.get("interpolation")
    )
    parser.add_argument("--static_dim", type=int, default=config.get("static_dim"))
    parser.add_argument("--uniform_sampling", action="store_true")
    parser.add_argument("--dropout", type=float, default=config.get("dropout", 0.1))
    parser.add_argument("--kl_weight", type=float, default=config.get("kl_weight", 0.1))
    parser.add_argument(
        "--recon_weight", type=float, default=config.get("recon_weight", 0.01)
    )
    parser.add_argument("--dt", type=float, default=config.get("dt", 1e-2))
    parser.add_argument("--method", type=str, default=config.get("method", "euler"))
    parser.add_argument("--full_seq_recon", action="store_true")

    # Training parameters
    parser.add_argument("--batch_size", type=int, default=config.get("batch_size"))
    parser.add_argument("--epochs", type=int, default=config.get("epochs"))
    parser.add_argument("--patience", type=int, default=config.get("patience"))
    parser.add_argument("--optimizer", type=str, default=config.get("optimizer"))
    parser.add_argument("--lr", type=float, default=config.get("lr"))
    parser.add_argument(
        "--weight_decay", type=float, default=config.get("weight_decay", 1e-4)
    )
    parser.add_argument("--num_workers", type=int, default=config.get("num_workers"))
    parser.add_argument("--device", type=str, default=config.get("device"))
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument("--scheduler", type=str, default=config.get("scheduler"))

    # Save parameters
    parser.add_argument("--saving_path", type=str, default=config.get("saving_path"))
    parser.add_argument(
        "--model_save_name", type=str, default=config.get("model_save_name")
    )
    parser.add_argument(
        "--model_saving_strategy", type=str, default=config.get("model_saving_strategy")
    )

    # Optuna hyperparameter optimization parameters
    parser.add_argument(
        "--use_optuna",
        action="store_true",
        help="Use Optuna for hyperparameter optimization",
    )
    parser.add_argument(
        "--optuna_n_trials", type=int, default=100, help="Number of Optuna trials"
    )
    parser.add_argument(
        "--optuna_metric",
        type=str,
        default="roc_auc",
        choices=["roc_auc", "pr_auc", "f1", "accuracy"],
        help="Metric to optimize",
    )
    parser.add_argument(
        "--optuna_direction",
        type=str,
        default="maximize",
        choices=["maximize", "minimize"],
        help="Optimization direction",
    )
    parser.add_argument(
        "--optuna_study_name",
        type=str,
        default="latentsde_optimization",
        help="Optuna study name",
    )
    parser.add_argument(
        "--optuna_timeout", type=int, default=config.get("optuna_timeout", 86400)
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
        weight_decay=args.weight_decay,
        lr_scheduler=choose_scheduler(args),
    )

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
    # 透传是否启用全时序重构
    setattr(model.model, "full_seq_recon", bool(getattr(args, "full_seq_recon", False)))

    # Train model
    model.fit(TRAIN_SET, VAL_SET)

    # Step 4: Evaluate the Model on Test Set
    start_time = time.time()
    predictions = model.classify(TEST_SET)
    end_time = time.time()
    spend_time = end_time - start_time
    print(f"Prediction time: {spend_time:.2f}s")

    metrics = calc_binary_classification_metrics(predictions, TEST_SET["y"])
    print(
        f'LatentSDE ROC_AUC: {metrics["roc_auc"]}, '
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

    if args.use_optuna:
        # Use Optuna for hyperparameter optimization
        from pyists.experiments.classification.parameters_search import (
            run_optuna_optimization,
        )
        from .hyperparameter_search import train_with_trial

        print(f"Starting Optuna optimization with {args.optuna_n_trials} trials...")
        best_params, best_value = run_optuna_optimization(
            args=args, train_with_trial=train_with_trial
        )

        print(f"\nOptuna optimization completed!")
        print(f"Best {args.optuna_metric}: {best_value}")
        print(f"Best parameters: {best_params}")

        # Update args with best parameters
        for key, value in best_params.items():
            setattr(args, key, value)

        print(f"\nTraining final model with best parameters...")
        cross_validation_classification(train, args=args)

        print(f"\nFinal model training completed with optimized parameters!")
    else:
        # Normal cross-validation training
        cross_validation_classification(train, args=args)


if __name__ == "__main__":
    # Get current folder path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parameters_file = os.path.join(current_dir, "parameters.yml")
    main(config_file=parameters_file)
