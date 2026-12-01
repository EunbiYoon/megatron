#!/bin/bash
#SBATCH --account=pi_dagarwal_umass_edu
#SBATCH --job-name=ttt-lora-5e-6-2g
#SBATCH --partition=gpu-highvram          # 변경
#SBATCH --nodes=1
#SBATCH --gpus=2                          # 변경
#SBATCH --constraint=l40s                 # 추가
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-06:00:00
#SBATCH --mail-user=eunbiyoon@umass.edu
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_10
#SBATCH --output=./slurm_logs/ttt-lora-5e-6-2g-%j.out

source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
conda activate /scratch/workspace/eunbiyoon_umass_edu-paper/eunbiyoon_umass_edu/.conda/envs/mg

cd /scratch/workspace/eunbiyoon_umass_edu-paper/megatron
mkdir -p slurm_logs
bash examples/tictactoe/run_agentic_pipeline_tictactoe_selfplay_fix_lora_lr5e6_2gpu.sh