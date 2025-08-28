from datetime import datetime
import json
import os
from optuna import Trial
import optuna
import torch
from pyists.utils.logging import logger


def objective(trial: Trial, args, trial_func):
    """Optuna """
    # set random seed
    seed = 42

    try:
        # train model with trial parameters
        metrics, params, flops, spend_time = trial_func(
            args=args, seed=seed, trial=trial
        )

        # output current Trial results
        result_metric = ""
        if args.optuna_metric == "accuracy":
            result_metric = metrics["accuracy"]
        elif args.optuna_metric == "f1":
            result_metric = metrics["f1"]
        elif args.optuna_metric == "roc_auc":
            result_metric = metrics["roc_auc"]
        elif args.optuna_metric == "pr_auc":
            result_metric = metrics["pr_auc"]
        else:
            result_metric = metrics["accuracy"]

        logger.info(
            f"======================== Trial #{trial.number} results ========================"
        )
        logger.info(f"optimization metrics ({args.optuna_metric}): {result_metric:.4f}")
        logger.info(
            f"all metrics: ROC_AUC={metrics['roc_auc']:.4f}, PR_AUC={metrics['pr_auc']:.4f}, F1={metrics['f1']:.4f}"
        )
        logger.info(
            f"         Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, Accuracy={metrics['accuracy']:.4f}"
        )
        params_str = f"{params/1000:.2f}K" if params is not None else "unknown"
        flops_str = f"{flops:.2f} MFLOPs" if flops is not None else "unknown"
        logger.info(
            f"parameters: {params_str}, FLOPs: {flops_str}, prediction time: {spend_time:.2f}s"
        )
        logger.info(f"================================================================")

        # return optimization metrics result
        return result_metric
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        # capture CUDA out of memory or other runtime errors
        error_msg = str(e)
        if "CUDA out of memory" in error_msg or "CUDA out of memory" in error_msg:
            logger.warning(
                f"Trial #{trial.number} CUDA out of memory, skip current trial: {error_msg}"
            )
        else:
            logger.warning(
                f"Trial #{trial.number} runtime error, skip current trial: {error_msg}"
            )

        # clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # notify Optuna to skip this trial
        raise optuna.TrialPruned()
    except Exception as e:
        # capture other all exceptions
        logger.error(f"Trial #{trial.number} unknown error, skip current trial: {str(e)}")

        # clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # notify Optuna to skip this trial
        raise optuna.TrialPruned()


def run_optuna_optimization(args, train_with_trial):
    """Run Optuna hyperparameter optimization"""
    logger.info(f"Start Optuna hyperparameter optimization, {args.optuna_n_trials} trials")

    # build Optuna database storage path
    os.makedirs(args.saving_path, exist_ok=True)
    optuna_db_path = os.path.join(args.saving_path, "optuna.db")
    optuna_storage = f"sqlite:///{optuna_db_path}"

    # add timestamp to study_name, avoid conflict with existing study
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    study_name = f"{args.optuna_study_name}_{timestamp}"

    # create Optuna study object
    study = optuna.create_study(
        study_name=study_name,
        storage=optuna_storage,
        direction=args.optuna_direction,
        load_if_exists=False,  # set to False, ensure creating new study
    )

    # define callback function when trial is completed
    def print_best_callback(study, trial):
        if study.best_trial.number == trial.number:
            logger.info(
                f"********************* New best parameters found! ******** *************"
            )
            logger.info(f"best {args.optuna_metric} value: {study.best_value:.4f}")
            logger.info(f"best parameter combination:")
            for param_name, param_value in study.best_trial.params.items():
                logger.info(f"    {param_name}: {param_value}")
            logger.info(f"*********************************************************")

    # run optimization
    study.optimize(
        lambda trial: objective(trial, args, train_with_trial),
        n_trials=args.optuna_n_trials,
        timeout=args.optuna_timeout,
        callbacks=[print_best_callback],  # add callback function
    )

    # output best parameters
    logger.info(f"best parameters: {study.best_params}")
    logger.info(f"best {args.optuna_metric} value: {study.best_value}")

    # save best parameters to file
    best_params = study.best_params
    best_params["best_value"] = study.best_value
    best_params["dataset"] = args.dataset
    best_params["metric"] = args.optuna_metric
    best_params["date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # create result directory
    results_dir = os.path.join(args.saving_path, "optuna_results")
    os.makedirs(results_dir, exist_ok=True)

    # save result to JSON file
    results_file = os.path.join(
        results_dir, f"best_params_{args.dataset}_{args.optuna_metric}.json"
    )
    with open(results_file, "w") as f:
        json.dump(best_params, f, indent=4)

    # save all trials results
    trials_file = os.path.join(
        results_dir, f"all_trials_{args.dataset}_{args.optuna_metric}.json"
    )
    trials_data = []
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            trial_data = {
                "number": trial.number,
                "params": trial.params,
                "value": trial.value,
                "state": str(trial.state),
            }
            trials_data.append(trial_data)

    with open(trials_file, "w") as f:
        json.dump(trials_data, f, indent=4)

    return study.best_params, study.best_value
