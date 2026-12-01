#!/bin/bash
#SBATCH --account=pi_dagarwal_umass_edu
#SBATCH --job-name=ttt-fix-2e-6
#SBATCH --partition=gpu-highvram          # 변경
#SBATCH --nodes=1
#SBATCH --gpus=4                          # 변경
#SBATCH --constraint=l40s                 # 추가
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=5-00:00:00
#SBATCH --qos=long                        # 추가
#SBATCH --exclude=gpu037,gpu038
#SBATCH --mail-user=eunbiyoon@umass.edu
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_10
#SBATCH --output=./slurm_logs/ttt-fix-2e-6-%j.out

source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
conda activate /scratch/workspace/eunbiyoon_umass_edu-paper/eunbiyoon_umass_edu/.conda/envs/mg

cd /scratch/workspace/eunbiyoon_umass_edu-paper/megatron
mkdir -p slurm_logs
bash examples/tictactoe/run_agentic_pipeline_tictactoe_selfplay_fix_lr2e6.sh