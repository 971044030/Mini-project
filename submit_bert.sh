#!/bin/bash

#SBATCH --job-name=bert_sentiment_analysis_1
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:v100:2
#SBATCH --output=/home/xingpeng001/6483_miniproject/bert_sentiment_analysis/results/slurm/slurm_%j.out
#SBATCH --error=/home/xingpeng001/6483_miniproject/bert_sentiment_analysis/results/slurm/slurm_%j.err

# NOTE:
# For a list of helpful flags to specify above, check out Slurm Overview in slurm.md.

module load Miniconda3  
conda activate bert
# tensorboard --logdir=./logs/tensorboard --port=6006 --host=0.0.0.0
python /home/xingpeng001/6483_miniproject/bert_sentiment_analysis/main.py  --mode full

