"""

"""

import argparse
import os
import time
import sys

sys.path.append(os.path.dirname(__file__).split("pyists")[0])
from pyists.classification import IVPVAE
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
    parser = argparse.ArgumentParser("Transformer")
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
    parser.add_argument("--model", type=str, default="IVP-VAE")
    parser.add_argument("--latent_dim", type=int, default=config.get("latent_dim"))
    parser.add_argument("--hidden_dim", type=int, default=config.get("hidden_dim"))
    parser.add_argument(
        "--hidden_layers", type=int, default=config.get("hidden_layers")
    )
    parser.add_argument("--odenet", type=str, default=config.get("odenet"))
    parser.add_argument("--activation", type=str, default=config.get("activation"))
    parser.add_argument(
        "--final_activation", type=str, default=config.get("final_activation")
    )
    parser.add_argument("--ode_solver", type=str, default=config.get("ode_solver"))
    parser.add_argument("--solver_step", type=float, default=config.get("solver_step"))
    parser.add_argument("--atol", type=float, default=config.get("atol"))
    parser.add_argument("--rtol", type=float, default=config.get("rtol"))
    parser.add_argument("--flow_layers", type=int, default=config.get("flow_layers"))
    parser.add_argument("--time_net", type=str, default=config.get("time_net"))
    parser.add_argument(
        "--time_hidden_dim", type=int, default=config.get("time_hidden_dim")
    )
    parser.add_argument("--obsrv_std", type=float, default=config.get("obsrv_std"))
    parser.add_argument("--prior_mu", type=float, default=config.get("prior_mu"))
    parser.add_argument("--prior_std", type=float, default=config.get("prior_std"))
    parser.add_argument("--extrap_full", action="store_true")
    parser.add_argument(
        "--combine_methods", type=str, default=config.get("combine_methods")
    )
    parser.add_argument("--norm", action="store_true")
    parser.add_argument("--kl_coef", type=float, default=config.get("kl_coef"))
    parser.add_argument("--ratio_zz", type=float, default=config.get("ratio_zz"))
    parser.add_argument("--ivp_solver", type=str, default=config.get("ivp_solver"))
    parser.add_argument(
        "--classifier_input", type=str, default=config.get("classifier_input")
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
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument("--scheduler", type=str, default=config.get("scheduler"))
    parser.add_argument("--uniform_sampling", action="store_true")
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
        "--optuna_study_name", type=str, default=None, help="Optuna study name"
    )
    parser.add_argument(
        "--optuna_timeout", type=int, default=86400, help="Optuna timeout"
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

    # Step 4: Evaluate the Model on Test Set
    start_time = time.time()
    predictions = model.classify(TEST_SET)
    end_time = time.time()
    spend_time = end_time - start_time
    print(f"Prediction time: {spend_time:.2f}s")

    # Step 5: Calculate Metrics
    metrics = calc_binary_classification_metrics(predictions, TEST_SET["y"])
    print(
        f'IVP-VAE ROC_AUC: {metrics["roc_auc"]}, '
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
