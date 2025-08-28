"""CLI tools to help run experiments with different models in PyISTS."""

import importlib
import os
from argparse import Namespace
import sys

sys.path.append(os.path.dirname(__file__).split("pyists")[0])

from pyists.utils.logging import logger
from pyists.cli.base import BaseCommand


# Fix path construction, use os.path.join to ensure correct path separators
base_path = os.path.dirname(__file__).split("pyists")[0]
mission_path = os.path.join(base_path, "pyists", "pyists", "experiments")
classification_path = os.path.join(mission_path, "classification")
cluster_path = os.path.join(mission_path, "cluster")
forecasting_path = os.path.join(mission_path, "forecasting")
imputation = os.path.join(mission_path, "imputation")

CLASSIFICATION_PATH_DICT = {
    "abcg": os.path.join(classification_path, "abcg"),
    "alnn_gru": os.path.join(classification_path, "alnn_gru"),
    "arctime_sde": os.path.join(classification_path, "arctime_sde"),
    "autoformer": os.path.join(classification_path, "autoformer"),
    "brits": os.path.join(classification_path, "brits"),
    "csai": os.path.join(classification_path, "csai"),
    "ctrl": os.path.join(classification_path, "ctrl"),
    "dual_dynamics": os.path.join(classification_path, "dual_dynamics"),
    "diffode": os.path.join(classification_path, "diffode"),
    "fedformer": os.path.join(classification_path, "fedformer"),
    "gru": os.path.join(classification_path, "gru"),
    "gru_delta_t": os.path.join(classification_path, "gru_delta_t"),
    "gru_ode_bayes": os.path.join(classification_path, "gru_ode_bayes"),
    "grud": os.path.join(classification_path, "grud"),
    "hcmonet": os.path.join(classification_path, "hcmonet"),
    "ipnet": os.path.join(classification_path, "ipnet"),
    "ivp_vae": os.path.join(classification_path, "ivp_vae"),
    "ivp_tmsde": os.path.join(classification_path, "ivp_tmsde"),
    "kap_cde": os.path.join(classification_path, "kap_cde"),
    "kedgn": os.path.join(classification_path, "kedgn"),
    "lstm": os.path.join(classification_path, "lstm"),
    "latentcde": os.path.join(classification_path, "latentcde"),
    "latentsde": os.path.join(classification_path, "latentsde"),
    "mamba": os.path.join(classification_path, "mamba"),
    "miam": os.path.join(classification_path, "miam"),
    "mrnn": os.path.join(classification_path, "mrnn"),
    "mtsformer": os.path.join(classification_path, "mtsformer"),
    "mtgnn": os.path.join(classification_path, "mtgnn"),
    "mtan": os.path.join(classification_path, "mtan"),
    "muse": os.path.join(classification_path, "muse"),
    "nuscr_net": os.path.join(classification_path, "nuscr_net"),
    "latentode": os.path.join(classification_path, "latentode"),
    "prime": os.path.join(classification_path, "prime"),
    "raindrop": os.path.join(classification_path, "raindrop"),
    "rnn": os.path.join(classification_path, "rnn"),
    "seft": os.path.join(classification_path, "seft"),
    "te_esn": os.path.join(classification_path, "te_esn"),
    "taiji_irts": os.path.join(classification_path, "taiji_irts"),
    "tlstm": os.path.join(classification_path, "tlstm"),
    "transformer": os.path.join(classification_path, "transformer"),
    "twister": os.path.join(classification_path, "twister"),
    "warpformer": os.path.join(classification_path, "warpformer"),
    "timecheat": os.path.join(classification_path, "timecheat"),
    "neural_lsp": os.path.join(classification_path, "neural_lsp"),
}

CLUSTER_PATH_DICT = {}

FORECASTING_PATH_DICT = {
    "autoformer": os.path.join(forecasting_path, "autoformer"),
    "brits": os.path.join(forecasting_path, "brits"),
    "bttf": os.path.join(forecasting_path, "bttf"),
    "crossformer": os.path.join(forecasting_path, "crossformer"),
    "csai": os.path.join(forecasting_path, "csai"),
    "csdi": os.path.join(forecasting_path, "csdi"),
    "diffode": os.path.join(forecasting_path, "diffode"),
    "dlinear": os.path.join(forecasting_path, "dlinear"),
    "dual_dynamics": os.path.join(forecasting_path, "dual_dynamics"),
    "etsformer": os.path.join(forecasting_path, "etsformer"),
    "fedformer": os.path.join(forecasting_path, "fedformer"),
    "film": os.path.join(forecasting_path, "film"),
    "fits": os.path.join(forecasting_path, "fits"),
    "frets": os.path.join(forecasting_path, "frets"),
    "gpvae": os.path.join(forecasting_path, "gpvae"),
    "gru": os.path.join(forecasting_path, "gru"),
    "gru_delta_t": os.path.join(forecasting_path, "gru_delta_t"),
    "grud": os.path.join(forecasting_path, "grud"),
    "hcmonet": os.path.join(forecasting_path, "hcmonet"),
    "imputeformer": os.path.join(forecasting_path, "imputeformer"),
    "informer": os.path.join(forecasting_path, "informer"),
    "ipnet": os.path.join(forecasting_path, "ipnet"),
    "itransformer": os.path.join(forecasting_path, "itransformer"),
    "ivp_vae": os.path.join(forecasting_path, "ivp_vae"),
    "koopa": os.path.join(forecasting_path, "koopa"),
    "latentcde": os.path.join(forecasting_path, "latentcde"),
    "latentode": os.path.join(forecasting_path, "latentode"),
    "latentsde": os.path.join(forecasting_path, "latentsde"),
    "lerp": os.path.join(forecasting_path, "lerp"),
    "locf": os.path.join(forecasting_path, "locf"),
    "lstm": os.path.join(forecasting_path, "lstm"),
    "mean": os.path.join(forecasting_path, "mean"),
    "median": os.path.join(forecasting_path, "median"),
    "miam": os.path.join(forecasting_path, "miam"),
    "micn": os.path.join(forecasting_path, "micn"),
    "moderntcn": os.path.join(forecasting_path, "moderntcn"),
    "mrnn": os.path.join(forecasting_path, "mrnn"),
    "mtan": os.path.join(forecasting_path, "mtan"),
    "nonstationary_transformer": os.path.join(forecasting_path, "nonstationary_transformer"),
    "patchtst": os.path.join(forecasting_path, "patchtst"),
    "prime": os.path.join(forecasting_path, "prime"),
    "pyraformer": os.path.join(forecasting_path, "pyraformer"),
    "reformer": os.path.join(forecasting_path, "reformer"),
    "revinscinet": os.path.join(forecasting_path, "revinscinet"),
    "saits": os.path.join(forecasting_path, "saits"),
    "scinet": os.path.join(forecasting_path, "scinet"),
    "seft": os.path.join(forecasting_path, "seft"),
    "segrnn": os.path.join(forecasting_path, "segrnn"),
    "stemgnn": os.path.join(forecasting_path, "stemgnn"),
    "tcn": os.path.join(forecasting_path, "tcn"),
    "tefn": os.path.join(forecasting_path, "tefn"),
    "tide": os.path.join(forecasting_path, "tide"),
    "timemixer": os.path.join(forecasting_path, "timemixer"),
    "timesnet": os.path.join(forecasting_path, "timesnet"),
    "transformer": os.path.join(forecasting_path, "transformer"),
    "trmf": os.path.join(forecasting_path, "trmf"),
    "usgan": os.path.join(forecasting_path, "usgan"),
}

IMPUTATION_PATH_DICT = {
    "autoformer": os.path.join(imputation, "autoformer"),
    "brits": os.path.join(imputation, "brits"),
    "bttf": os.path.join(imputation, "bttf"),
    "crossformer": os.path.join(imputation, "crossformer"),
    "csai": os.path.join(imputation, "csai"),
    "csdi": os.path.join(imputation, "csdi"),
    "dlinear": os.path.join(imputation, "dlinear"),
    "etsformer": os.path.join(imputation, "etsformer"),
    "fedformer": os.path.join(imputation, "fedformer"),
    "film": os.path.join(imputation, "film"),
    "fits": os.path.join(imputation, "fits"),
    "frets": os.path.join(imputation, "frets"),
    "gpvae": os.path.join(imputation, "gpvae"),
    "imputeformer": os.path.join(imputation, "imputeformer"),
    "informer": os.path.join(imputation, "informer"),
    "itransformer": os.path.join(imputation, "itransformer"),
    "koopa": os.path.join(imputation, "koopa"),
    "lerp": os.path.join(imputation, "lerp"),
    "locf": os.path.join(imputation, "locf"),
    "mean": os.path.join(imputation, "mean"),
    "median": os.path.join(imputation, "median"),
    "micn": os.path.join(imputation, "micn"),
    "ivp_vae": os.path.join(imputation, "ivp_vae"),
    "gru_delta_t": os.path.join(imputation, "gru_delta_t"),
    "gru": os.path.join(imputation, "gru"),
    "grud": os.path.join(imputation, "grud"),
    "hcmonet": os.path.join(imputation, "hcmonet"),
    "ipnet": os.path.join(imputation, "ipnet"),
    "seft": os.path.join(imputation, "seft"),
    "latentcde": os.path.join(imputation, "latentcde"),
    "latentsde": os.path.join(imputation, "latentsde"),
    "mamba": os.path.join(imputation, "mamba"),
    "miam": os.path.join(imputation, "miam"),
    "mrnn": os.path.join(imputation, "mrnn"),
    "mtsformer": os.path.join(imputation, "mtsformer"),
    "transformer": os.path.join(imputation, "transformer"),
    "moderntcn": os.path.join(imputation, "moderntcn"),
    "timemixer": os.path.join(imputation, "timemixer"),
    "tcn": os.path.join(imputation, "tcn"),
    "nonstationary_transformer": os.path.join(imputation, "nonstationary_transformer"),
    "patchtst": os.path.join(imputation, "patchtst"),
    "prime": os.path.join(imputation, "prime"),
    "pyraformer": os.path.join(imputation, "pyraformer"),
    "reformer": os.path.join(imputation, "reformer"),
    "revinscinet": os.path.join(imputation, "revinscinet"),
    "saits": os.path.join(imputation, "saits"),
    "scinet": os.path.join(imputation, "scinet"),
    "segrnn": os.path.join(imputation, "segrnn"),
    "stemgnn": os.path.join(imputation, "stemgnn"),
    "tefn": os.path.join(imputation, "tefn"),
    "tide": os.path.join(imputation, "tide"),
    "timesnet": os.path.join(imputation, "timesnet"),
    "trmf": os.path.join(imputation, "trmf"),
    "usgan": os.path.join(imputation, "usgan"),
}

ABNOMALY_PATH_DICT = {}

REGRESSION_PATH_DICT = {}

MODEL_LIST = (
    CLASSIFICATION_PATH_DICT.keys()
    | CLUSTER_PATH_DICT.keys()
    | FORECASTING_PATH_DICT.keys()
    | IMPUTATION_PATH_DICT.keys()
    | ABNOMALY_PATH_DICT.keys()
    | REGRESSION_PATH_DICT.keys()
)

# Create a case-insensitive model list
MODEL_LIST_LOWER = {model.lower(): model for model in MODEL_LIST}


MISSION_TYPE_DICT = {
    "classification": ["cls", "classification"],
    "cluster": ["clu", "clus", "cluster"],
    "anomaly_detection": ["a", "ad", "anomaly_detection"],
    "forecasting": ["f", "forecasting"],
    "regression": ["r", "reg", "regression"],
    "imputation": ["imp", "imputation"],
}


def exp_command_factory(args: Namespace):
    # Get all unknown parameters
    import sys

    unknown_args = sys.argv[1:]  # Get all command line arguments

    # Filter out known parameters
    known_params = ["exp", "--model", "-m", "--type", "-t", "--default", "--run"]
    filtered_args = []
    i = 0
    while i < len(unknown_args):
        if unknown_args[i] == "exp":
            i += 1  # Skip parameter and its value
        elif unknown_args[i].startswith("--") or unknown_args[i].startswith("-"):
            if unknown_args[i] in ["--default", "--run"]:
                i += 1
            elif unknown_args[i] in [
                "--model",
                "-m",
                "--type",
                "-t",
            ]:
                i += 2
            else:
                # Handle --param value or -p value format
                if i + 1 < len(unknown_args) and not (
                    unknown_args[i + 1].startswith("-")
                    or unknown_args[i + 1].startswith("--")
                ):
                    filtered_args.append(unknown_args[i])
                    filtered_args.append(unknown_args[i + 1])
                    i += 2
                else:
                    filtered_args.append(unknown_args[i])
                    i += 1
        else:
            filtered_args.append(unknown_args[i])
            i += 1

    # Add run parameter
    run_flag = "--run" in unknown_args or "-r" in unknown_args

    # args remove known parameters
    args = Namespace(**{k: v for k, v in vars(args).items() if k not in known_params})

    return ExpCommand(
        args.model,
        args.type,
        args.default,
        filtered_args,  # Pass filtered unknown parameter list
        run_flag,  # Add run parameter
    )


class ExpCommand(BaseCommand):


    @staticmethod
    def register_subcommand(parser):
        sub_parser = parser.add_parser(
            "exp",
            help="CLI tools helping experiments PyISTS.",
        )
        sub_parser.add_argument(
            "-m",
            "--model",
            dest="model",
            required=True,
            help=f"Choose a model to experiment. Available models: {', '.join(MODEL_LIST)}",
        )

        sub_parser.add_argument(
            "-t",
            "--type",
            "--mission_type",
            "--mission-type",
            dest="type",
            required=True,
            choices=[
                "classification",
                "imputation",
                "forecasting",
                "clustering",
                "cls",
                "imp",
                "fore",
                "clus",
            ],
            help=f"Choose a mission type to experiment. Available mission types: {', '.join(MISSION_TYPE_DICT.keys())}",
        )

        sub_parser.add_argument(
            "--default",
            dest="default",
            action="store_true",
            help="Show the recommended parameters for the selected model.",
        )

        sub_parser.add_argument(
            "-r",
            "--run",
            dest="run",
            action="store_true",
            help="Run the experiment with the given parameters.",
        )

        sub_parser.set_defaults(func=exp_command_factory)

    def __init__(
        self,
        model: str,
        type: str,
        default: bool,
        remain_params: list,
        run: bool = False,
    ):
        self._model_lower = model.lower()  # Store lowercase version of model name
        self._model_original = model  # Store original model name
        self._type = type.lower()
        self._default = default
        self._remain_params = remain_params
        self._run = run  # Add run attribute

    def checkup(self):
        # """Run some checks on the arguments to avoid error usages"""
        # self.check_if_under_root_dir(strict=True)

        if self._model_lower is not None:
            # Modify here to use case-insensitive model list
            assert self._model_lower in MODEL_LIST_LOWER, (
                f"Model {self._model_lower} is not supported, "
                f"please choose from {MODEL_LIST}"
            )
            # Get original case model name
            self._model_original = MODEL_LIST_LOWER[self._model_lower]
        if self._type is not None:
            assert self._type in MISSION_TYPE_DICT, (
                f"Mission type {self._type} is not supported, "
                f"please choose from {MISSION_TYPE_DICT.keys()}"
            )

    def get_module_(self):
        """Get the path of the module and model type.

        Returns:
            tuple: (module, model_type)
        """
        model_name = self._model_original  # Use original case model name
        mission_type = self._type

        # Determine task type
        if mission_type in MISSION_TYPE_DICT["classification"]:
            mt = "classification"
        elif mission_type in MISSION_TYPE_DICT["anomaly_detection"]:
            mt = "anomaly_detection"
        elif mission_type in MISSION_TYPE_DICT["forecasting"]:
            mt = "forecasting"
        elif mission_type in MISSION_TYPE_DICT["cluster"]:
            mt = "cluster"
        elif mission_type in MISSION_TYPE_DICT["imputation"]:
            mt = "imputation"
        elif mission_type in MISSION_TYPE_DICT["regression"]:
            mt = "regression"
        else:
            raise ValueError(
                f"Mission type {mission_type} is not supported, "
                f"please choose from {MISSION_TYPE_DICT.keys()}"
            )

        # Build module path
        module_path = f"pyists.experiments.{mt}.{model_name}.{model_name}_main"

        # try:
        # Import module
        module = importlib.import_module(module_path)
        return module, mt
        # except ImportError:
        #     logger.error(f"error: module {module_path} not found")
        #     sys.exit(1)

    def analytical_parameter(self):
        # Convert parameter list to dictionary
        remain_params_dict = {}

        # Process remaining parameter list, convert to dictionary
        i = 0
        while i < len(self._remain_params):
            param = self._remain_params[i]

            # check if parameter starts with '-' or '--'
            if param.startswith("--"):
                key = param[2:]  # remove '--' prefix

                # collect all subsequent values that do not start with '-'
                values = []
                j = i + 1
                while j < len(self._remain_params) and not self._remain_params[
                    j
                ].startswith("-"):
                    values.append(self._remain_params[j])
                    j += 1

                if values:
                    # If there is only one value, store directly, otherwise store as list
                    if len(values) == 1:
                        remain_params_dict[key] = values[0]
                    else:
                        remain_params_dict[key] = values
                    i = j  # Update index position
                else:
                    # If there is no value, treat it as a boolean flag
                    remain_params_dict[key] = True
                    i += 1
            elif param.startswith("-"):
                key = param[1:]  # remove '-' prefix

                # collect all subsequent values that do not start with '-'
                values = []
                j = i + 1
                while j < len(self._remain_params) and not self._remain_params[
                    j
                ].startswith("-"):
                    values.append(self._remain_params[j])
                    j += 1

                if values:
                    # If there is only one value, store directly, otherwise store as list
                    if len(values) == 1:
                        remain_params_dict[key] = values[0]
                    else:
                        remain_params_dict[key] = values
                    i = j  # Update index position
                else:
                    # If there is no value, treat it as a boolean flag
                    remain_params_dict[key] = True
                    i += 1
            else:
                # if parameter does not start with '-' or '--', treat it as positional parameter
                remain_params_dict[f"positional_{i}"] = param
                i += 1

        return remain_params_dict

    def load_parameter(self):
        """load parameters

        Returns:
            dict: parameter dictionary
        """
        import yaml
        import os

        # Get module and task type
        module, mt = self.get_module_()

        # Get module directory
        module_dir = os.path.dirname(module.__file__)
        # Parameter file path
        param_file = os.path.join(module_dir, "parameters.yml")

        # Load parameters
        with open(param_file, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)

        # Parse command line arguments
        remain_params_dict = self.analytical_parameter()

        # Update parameters
        params.update(remain_params_dict)

        return params

    def build_command(self):
        """build command

        Returns:
            str: command string
        """
        # Get module and task type
        module, mt = self.get_module_()

        # Get parameters
        params = self.load_parameter()

        # Build command
        command = f"python -m pyists.experiments.{mt}.{self._model_original}.{self._model_original}_main"  # Use original case model name

        # Add parameters
        for key, value in params.items():
            if key.startswith("positional_"):
                command += f" {value}"
            elif isinstance(value, bool):
                if value:
                    command += f" --{key}"
            elif isinstance(value, list):
                # List parameter processing
                values_str = " ".join(str(v) for v in value)
                command += f" --{key} {values_str}"
            else:
                command += f" --{key} {value}"

        return command

    def run(self):
        """run the command"""
        self.checkup()

        if self._default:
            # Show recommended parameters
            params = self.load_parameter()
            print("Recommended parameters:")
            for key, value in params.items():
                print(f"  {key}: {value}")

        if self._run:
            # Run command
            command = self.build_command()
            print(f"Running command: {command}")
            os.system(command)
