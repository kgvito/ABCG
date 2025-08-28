"""

"""

import argparse
import os
import time
import sys
import torch

sys.path.append(os.path.dirname(__file__).split("pyists")[0])
from pyists.experiments.utils.scheduler import choose_scheduler
from pyists.classification import ABCG
from pyists.data.dataset.utils.split import split_dataset
from pyists.classification.abcg.data_process.data_processing import preprocess_data
from pyists.experiments.utils.parser import parse_config_file
from pyists.experiments.utils.weight import get_class_weight
from pyists.optim.utils import get_optimizer
from pyists.utils.metrics import calc_binary_classification_metrics
from pyists.utils.random import set_random_seed
from pyists.experiments.utils import cross_validation_classification


def parse_args(config: dict = None, config_file: str = None) -> argparse.Namespace:
    # ... existing code ...
    parser = argparse.ArgumentParser("ABCG")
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
    parser.add_argument("--model", type=str, default="ABCG")
    parser.add_argument("--d_model", type=int, default=config.get("d_model"))
    parser.add_argument("--n_hidden", type=int, default=config.get("n_hidden"))
    parser.add_argument("--n_layers", type=int, default=config.get("n_layers"))
    parser.add_argument("--n_heads", type=int, default=config.get("n_heads"))
    parser.add_argument("--kernel_size", type=int, default=config.get("kernel_size"))
    parser.add_argument("--stride", type=int, default=config.get("stride"))
    parser.add_argument("--groups", type=int, default=config.get("groups"))
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--activate", type=str, default=config.get("activate"))
    parser.add_argument("--dropout", type=float, default=config.get("dropout"))
    parser.add_argument(
        "--label_smoothing", type=float, default=config.get("label_smoothing")
    )
    parser.add_argument("--l2_reg", type=float, default=config.get("l2_reg", 1e-4))
    parser.add_argument(
        "--feature_dropout", type=float, default=config.get("feature_dropout", 0.2)
    )
    parser.add_argument("--mamba_layers", type=int, default=config.get("mamba_layers"))
    parser.add_argument("--is_ca", action="store_true")
    parser.add_argument("--is_gated", action="store_true")
    parser.add_argument(
        "--time_activate", type=str, default=config.get("time_activate")
    )
    parser.add_argument("--cnn_type", type=str, default=config.get("cnn_type"))
    parser.add_argument("--fusion_type", type=str, default=config.get("fusion_type"))
    parser.add_argument("--smooth_func", type=str, default=config.get("smooth_func"))
    parser.add_argument("--smooth_type", type=str, default=config.get("smooth_type"))
    parser.add_argument("--noise_level", type=float, default=config.get("noise_level"))
    parser.add_argument("--time_feature", action="store_true")
    parser.add_argument("--encoder_type", type=str, default=config.get("encoder_type"))
    parser.add_argument(
        "--t_embedding_type", type=str, default=config.get("t_embedding_type")
    )
    parser.add_argument("--gate_type", type=str, default=config.get("gate_type"))
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=config.get("batch_size"))
    parser.add_argument("--epochs", type=int, default=config.get("epochs"))
    parser.add_argument("--patience", type=int, default=config.get("patience"))
    parser.add_argument("--optimizer", type=str, default=config.get("optimizer"))
    parser.add_argument("--lr", type=float, default=config.get("lr"))
    parser.add_argument("--num_workers", type=int, default=config.get("num_workers"))
    parser.add_argument("--device", type=str, default=config.get("device"))
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument("--scheduler", type=str, default=config.get("scheduler"))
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

    # Add parameters for optimization
    parser.add_argument("--seed", type=int, default=42, help="random seed")

    # Optuna hyperparameter optimization parameters
    parser.add_argument(
        "--use_optuna", action="store_true", help="whether to use Optuna for hyperparameter optimization"
    )
    parser.add_argument(
        "--optuna_n_trials", type=int, default=100, help="Optuna optimization trial times"
    )
    parser.add_argument(
        "--optuna_metric", type=str, default="accuracy", help="Optuna optimization objective metric"
    )
    parser.add_argument(
        "--optuna_direction", type=str, default="maximize", help="Optuna optimization direction"
    )
    parser.add_argument(
        "--optuna_study_name", type=str, default=None, help="Optuna study name"
    )
    parser.add_argument(
        "--optuna_timeout", type=int, default=config.get("optuna_timeout", 86400)
    )

    args, _ = parser.parse_known_args()

    return args

def param_selection(trial, args, train_func, DATA) -> argparse.Namespace:
    # Define parameters to be optimized
    args.d_model = trial.suggest_categorical("d_model", [8,16, 32, 64])
    args.n_hidden = trial.suggest_categorical("n_hidden", [8,16, 32, 64])
    args.n_layers = trial.suggest_int("n_layers", 1, 4)
    args.n_heads = trial.suggest_categorical("n_heads", [1, 2, 4])
    args.mamba_layers = trial.suggest_int("mamba_layers", 1, 3)
    args.dropout = trial.suggest_categorical("dropout", [0.1, 0.2,0.3,0.4,0.5,0.6,0.7])
    args.label_smoothing = trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1, 0.15, 0.2])
    args.l2_reg = trial.suggest_categorical("l2_reg", [0.0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3])
    args.feature_dropout = trial.suggest_categorical("feature_dropout", [0.0, 0.1, 0.2, 0.3, 0.4])
    args.time_feature = trial.suggest_categorical("time_feature", [True, False])
    args.lr = trial.suggest_categorical("lr", [1e-4,5e-4,1e-3,5e-3, 1e-2])
    args.batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
    args.class_weight = trial.suggest_categorical("class_weight", [True, False])
    args.weight_decay = trial.suggest_categorical("weight_decay", [0.0, 1e-5, 1e-4, 5e-4, 1e-3])
    args.encoder_type = trial.suggest_categorical("encoder_type", ["gru", "mamba"])
    args.t_embedding_type = trial.suggest_categorical("t_embedding_type", ["enhanced", "timevector"])
    args.gate_type = trial.suggest_categorical("gate_type", ["attention", "conv", "adaptive"])
    # Run single training evaluation
    result = train_func(args=args, seed=args.seed, DATA=DATA)
    
    # Return optimization objective (here using F1 score as optimization objective)
    return result["accuracy"]

def train(args=None, seed=42):

    set_random_seed(seed)
    # Load data
    DATA = preprocess_data(
        args.dataset,
        smoother=args.smooth_func,
        missing_rate=args.missing_rate,
        noise_level=args.noise_rate,
        subset="set-a",
    )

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
    model = ABCG(
        n_features=META_SET["n_features"],
        n_steps=META_SET["n_steps"],
        n_classes=len(torch.unique(torch.tensor(TRAIN_SET["y"]))),
        d_model=args.d_model,
        n_hidden=args.n_hidden,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        kernel_size=args.kernel_size,
        stride=args.stride,
        groups=args.groups,
        bias=args.bias,
        activate=args.activate,
        dropout=args.dropout,
        mamba_layers=args.mamba_layers,
        is_ca=args.is_ca,
        is_gated=args.is_gated,
        time_activate=args.time_activate,
        cnn_type=args.cnn_type,
        fusion_type=args.fusion_type,
        smooth_func=args.smooth_func,
        smooth_type=args.smooth_type,
        static_dim=META_SET["static_dim"],
        time_feature=args.time_feature,
        class_weight=class_weight,
        label_smoothing=args.label_smoothing,
        l2_reg=args.l2_reg,
        feature_dropout=args.feature_dropout,
        noise_level=args.noise_level,
        encoder_type=args.encoder_type,
        t_embedding_type=args.t_embedding_type,
        gate_type=args.gate_type,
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

    # Step 4: Evaluate the Model on Test Set
    start_time = time.time()
    predictions = model.classify(TEST_SET)
    end_time = time.time()
    spend_time = end_time - start_time
    print(f"Prediction time: {spend_time:.2f}s")

    # Step 5: Calculate Metrics
    metrics = calc_binary_classification_metrics(predictions, TEST_SET["y"])
    print(
        f'ABCG ROC_AUC: {metrics["roc_auc"]}, '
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
    print(
        f"args.saving_path: {args.saving_path}, args.model: {args.model}, args.dataset: {args.dataset}"
    )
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
        save_path,
        "m" + str(args.missing_rate),
        "n" + str(args.noise_rate),
        "g" + str(args.is_gated),
        "c" + str(args.is_ca),
        "s" + str(args.smooth_func),
        "f" + str(args.fusion_type),
        "cn" + str(args.cnn_type),
        "gt" + str(args.gate_type),
        "st" + str(args.smooth_type),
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
