# src — ML4ClimateChange Source Code

## Purpose

Codice sorgente Python modulare per la pipeline di machine learning e deep learning per l'early-warning di ondate di calore in Capitanata su dati ERA5-Land e Z500.

## Ownership

- `src/data/` — acquisizione, pre-processing, calcolo percentili e labeling (PA vs flat), merge NetCDF
- `src/models/` — definizioni architetture PyTorch (LSTM, 1D-CNN, BiLSTM, ResNet1D) e wrapper scikit-learn
- `src/training/` — pipeline di training e tuning iperparametri su split train/val
- `src/evaluation/` — protocollo di valutazione, benchmark comparativi, metriche (F1, ROC-AUC, PR-AUC, BSS) e bootstrap
- `src/visualization/` — generazione grafici e viewer HTML retrospettivo basato sugli score reali salvati dal benchmark

## Local Contracts

- **No Data Leakage:** Tutte le statistiche di normalizzazione, soglie climatologiche (P90) e parametri di calibrazione devono essere calcolati rigorosamente solo sul training set (1950–2010).
- **Split Temporale:**
  - Train: 1950–2010
  - Validation: 2011–2017
  - Test: 2018–2024
- **Lead Time:** Finestra di lookback standard di 7 giorni, previsione target a LEAD +3 giorni.
- **Formati Dati:** Input primario NetCDF `era5land_capitanata_1950_2024.nc` (513 celle terrestri), tensori e feature matrix strutturati via `FeatureStore`.
- **Mappa retrospettiva:** Il browser usa score per-riga precomputati, soglie scelte sulla validation e target test osservati; non esegue inferenza e non deve usare dati demo come fallback.

## Work Guidance

- Mantenere la compatibilità sia per esecuzione locale che batch su cluster SLURM.
- Le modifiche al protocollo di feature extraction devono riflettersi nei test in `tests/test_capitanata_protocol.py`.
- Evitare dipendenze non tracciate in `requirements.txt`.
- Rigenerare `src/visualization/data/capitanata_map_data.{js,json}` solo da artefatti benchmark verificati e Z500 ERA5 osservato a `t-3`, fornendo gli input pesanti tramite gli argomenti di `generate_map_data.py`.

## Verification

- Esecuzione test unitari: `.venv/bin/python -m unittest discover tests`

## Child DOX Index

*(Nessun child DOX; `src/` gestisce direttamente i propri sottomoduli).*
