# tests — Test Suite & Protocol Validation

## Purpose

Suite di test automatici per verificare l'integrità del protocollo dati, l'assenza di data leakage temporale, la coerenza delle finestre temporali e il funzionamento dei modelli.

## Ownership

- `tests/test_capitanata_protocol.py` — verifica confini di split (train/val/test), assenza di overlap/leakage e campionamento deterministico
- `tests/test_capitanata_models.py` — test di istanziazione, forward pass e compatibilità delle architetture ML/DL
- `tests/test_map_visualization.py` — verifica serializzazione binaria, ordine degli score e uso esclusivo dello schema retrospettivo reale

## Local Contracts

- Tutti i test devono poter essere eseguiti in locale con `python -m unittest discover tests` senza richiedere accesso a GPU o al cluster.
- I test sul protocollo devono validare rigorosamente che la finestra di lookback si chiuda a $LEAD$ giorni prima della data target (es. 3 giorni prima).

## Work Guidance

- Ogni nuova architettura aggiunta a `src/models/` deve avere un test di istanziazione e forward pass in `test_capitanata_models.py`.
- Eventuali modifiche alle definizioni delle feature in `src/evaluation/capitanata_protocol.py` richiedono l'aggiornamento dei test corrispondenti.

## Verification

- `.venv/bin/python -m unittest discover tests`

## Child DOX Index

*(Nessun child DOX).*
