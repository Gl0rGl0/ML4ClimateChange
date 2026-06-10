#!/bin/bash
#SBATCH -N 1                                           # Numero di nodi richiesti (c'è solo 1 nodo)
#SBATCH --job-name=ml4climate                          # Nome del job su Slurm
#SBATCH --output=log_out_%j.out                        # Log di output (salvato nella directory corrente, %j inserisce l'ID del Job)
#SBATCH --error=log_error_%j.err                       # Log degli errori (%j inserisce l'ID del Job)
#SBATCH --time=01:00:00                                # Tempo massimo di esecuzione (HH:MM:SS) - 1 ora è sicura
#SBATCH --mem=32000                                    # Memoria RAM richiesta (32GB è abbondante e si alloca più velocemente di 96GB)
#SBATCH --qos=normal                                   # Quality of Service (normal)
#SBATCH --gres=gpu:1                                   # Richiesta di 1 GPU NVIDIA T4
#SBATCH --partition=batch                              # Partizione di esecuzione (batch, limite max 48 ore)

# 1. Spostati nella cartella del progetto sulla VM
cd /home/dlstudenti/mldm/felappi/ML4ClimateChange/

# 2. Attiva l'ambiente di lavoro
# Se usi virtualenv/venv (consigliato), scommenta la riga sotto:
source .venv/bin/activate

# Se invece usi Anaconda/Conda, scommenta le due righe sotto e inserisci il nome del tuo ambiente conda:
# source ~/.bashrc
# conda activate <nome_del_tuo_ambiente_conda>

# 3. Esecuzione dello script Python di training con parametri a scelta
python3 train.py --start-year 2023 --end-year 2025 --epochs 20 --batch-size 32 --look-back 7 --horizon 14

