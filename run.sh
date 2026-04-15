#!/bin/bash

export MODEL_SAVE_PATH="path/to/your/saving/directory"

source .venv/bin/activate

for method in SAFER; do
	for dataset_name in yelp agnews hsol; do
		for score_name in md badacts; do
			for poisoner_name in badnets addsent stylebkd synbkd; do
				python main.py \
					--dataset_name "$dataset_name" \
					--poisoner_name "$poisoner_name" \
					--method $method \
					--score_name $score_name \
					--model_name bert-base-uncased 
					# --model_name roberta-base
			done
		done
	done
done
