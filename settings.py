import os
from datetime import datetime
import yaml
from argparse import ArgumentParser


parser = ArgumentParser(description="Run Recursive KDE Probability Density Estimation Animation")
parser.add_argument('--config', type=str, default="configs/openbackdoor_final.yaml", help='Path to the configuration YAML file')
parser.add_argument('--dataset_name', type=str, help='Name of the dataset to use')
parser.add_argument('--poisoner_name', type=str, help='Name of the poisoner to use')
parser.add_argument('--defender_name', type=str, help='Name of the defender to use')
parser.add_argument('--reduced_dim', type=int, help='Reduced dimension to use')
parser.add_argument('--bandwidth', type=float, help='Bandwidth for Recursive KDE')
parser.add_argument('--method', type=str, help='Method to use')
parser.add_argument('--not_load_scores', action='store_true', help='Whether to load existing scores')
parser.add_argument('--not_load_victim', action='store_true', help='Whether to load existing victim model')
parser.add_argument('--num_train_epochs', type=int, help='Number of epochs for backdoor training')
parser.add_argument('--score_name', type=str, help='Name of the score to use')
parser.add_argument('--attacker_name', type=str, help='Name of the attacker to use')
parser.add_argument('--de_method', type=str, help='Density estimation method to use (kde or gbht)')
parser.add_argument('--model_name', type=str, help='Victim model name to use')
parser.add_argument('--results_path', type=str, default="./results", help='Path to save results')
parser.add_argument('--bki_epochs', type=int, default=10, help='Number of epochs for BKI training')
parser.add_argument('--safer_lambd', type=float, help='SAFER lambda value to use')
parser.add_argument('--poison_ratio', type=float, help='Poison ratio in test set')
parser.add_argument('--safer_alpha', type=float, help='SAFER alpha value to use')
args = parser.parse_args()

config_path = args.config
with open(config_path, "r", encoding="utf-8") as f:
	configs = yaml.load(f, Loader=yaml.Loader)

if args.poisoner_name is not None:
	configs["backdoor_kwargs"]["attacker"]["poisoner"]["name"] = args.poisoner_name

if args.dataset_name is not None:
	configs["backdoor_kwargs"]["poison_dataset"]["name"] = args.dataset_name
	configs["backdoor_kwargs"]["target_dataset"]["name"] = args.dataset_name

if args.defender_name is not None:
	configs["backdoor_kwargs"]["defender"]["name"] = args.defender_name

if args.reduced_dim is not None:
	configs["experimental_kwargs"]["score_kwargs"]["score_specific_kwargs"]["mahalanobis"]["reduced_dim"] = int(args.reduced_dim)

if args.bandwidth is not None:
	configs["experimental_kwargs"]["oscs_kwargs"]["rkde_kwargs"]["bandwidth"] = args.bandwidth

if args.method is not None:
	configs["experimental_kwargs"]["method"] = args.method

if args.not_load_scores is not None:
	configs["experimental_kwargs"]["score_kwargs"]["load_scores"] = not args.not_load_scores

if args.not_load_victim is not None:
	configs["backdoor_kwargs"]["victim"]["load"] = not args.not_load_victim

if args.num_train_epochs is not None:
	configs["backdoor_kwargs"]["attacker"]["train"]["epochs"] = int(args.num_train_epochs)

if args.score_name is not None:
	configs["experimental_kwargs"]["score_kwargs"]["name"] = args.score_name

if args.attacker_name is not None:
	configs["backdoor_kwargs"]["attacker"]["name"] = args.attacker_name

if args.de_method is not None:
	configs["experimental_kwargs"]["safer_kwargs"]["de_kwargs"]["name"] = args.de_method

if args.model_name is not None:
	configs["backdoor_kwargs"]["victim"]["model_name"] = args.model_name

if args.bki_epochs is not None:
	configs["backdoor_kwargs"]["defender"]["bki_epochs"] = int(args.bki_epochs)

if args.results_path is not None:
	configs["results_path"] = args.results_path

if args.safer_lambd is not None:
	configs["experimental_kwargs"]["safer_kwargs"]["lambd"] = float(args.safer_lambd)

if args.poison_ratio is not None:
	configs["experimental_kwargs"]["poison_ratio"] = float(args.poison_ratio)

if args.safer_alpha is not None:
	configs["experimental_kwargs"]["safer_kwargs"]["alpha"] = float(args.safer_alpha)

current_time = datetime.now()
timestamp_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
RESULTS_PATH = os.path.join(configs["results_path"], f"{timestamp_str}")

os.makedirs(RESULTS_PATH, exist_ok=True)