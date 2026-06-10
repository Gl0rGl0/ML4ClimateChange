In base al progetto mettere i codici python in code/{dir}

cp -r ./file mldm@10.20.30.43:/home/dlstudenti/mldm/felappi/ML4ClimateChange/ 	 	# Copiare da PC a VM
scp -r mldm@10.20.30.43:/home/dlstudenti/mldm/felappi/ML4ClimateChange/ ./file 		# Copiare dalla VM al PC

sbatch avvio		# Avviare lo script "avvio" e crea un job con un id#
squeue			# Controllare la coda
cat logs/log_id#_.log	# Controllare l'output del codice
cat logs/err_id#_.err	# Verificare se ci sono errori

Spostare ./result_local sul proprio PC per fare l'analisi visuale (png, gif, ...)
