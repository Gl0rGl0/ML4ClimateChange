# Dati mancanti — stato al 2026-06-10 12:42

Riferimento rapido per chi lavora sul progetto: cosa abbiamo, cosa manca, come arriva.

## 1. Dataset del modello (Po, box 46N-45N / 9E-10E, 0.25°, giornaliero)

| Variabile | Copertura | Mancante | Fonte / come arriva |
|---|---|---|---|
| tmax, tmin, tmean | **1950-2024 completi** | — | Open-Meteo (`models=era5`, `elevation=nan`, UTC), validati vs CDS: media 0.03°C, coda >0.2°C ≤0.31% |
| z500 (geopotenziale 500 hPa, media giornaliera) | 1950-1967 + 2018-2023 (24/75 anni) | **1968-2017 e 2024 (51 anni)** | coda CDS `derived-era5-pressure-levels-daily-statistics`, pool automatico `--inflight 6`; il CDS serializza per utente (~2 anni/ora) → stima completamento: **11 giugno pomeriggio/sera** |
| dewpoint, swvl1 | solo demo 2018-2023 | (non servono) | testati-neutri, esclusi dal modello finale |

Lo **stadio B** (valutazione modello completo +z500 su train 1950-2010 / val 2011-2017 /
test 2018-2024) parte da solo quando i 51 chunk z500 sono arrivati (`run_75y_eval.sh`,
log su `data/eval_75y.log`). Lo **stadio A** (solo termiche) è già fatto:
PR-AUC 0.720 [0.605-0.824], ROC-AUC 0.960, BSS +0.313 — vedi `data/eval_75y_termiche.log`.

Vincoli CDS scoperti (perché non si fa più in fretta):
- limite di costo = **1 anno per richiesta** su tutti i dataset rilevanti (orari e daily-statistics);
- la coda **serializza le richieste dello stesso utente** (~2 consegne/ora osservate);
- Open-Meteo NON ha campi in quota (niente z500) e ARCO-ERA5 su GCS è chunked ora×globo
  (75 anni di un box piccolo ≈ 2.6 TB di transfer: impraticabile).

## 2. Lacune della richiesta ERA5 "di gruppo" (oraria 00/06/12/18, Europa, 1°)

Per chi usa la richiesta con 9 variabili di superficie a 4 istanti/giorno:

1. **tmax/tmin da 4 istanti**: sottostima sistematica (~0.5-1.5°C) del massimo sulle 24h.
   Utilizzabile SOLO ricalcolando le soglie percentili sugli stessi dati; numeri non
   confrontabili con i nostri. Meglio: `derived-era5-single-levels-daily-statistics`
   con `daily_maximum`/`daily_minimum`/`daily_mean` su `frequency: 1_hourly`.
2. **total_precipitation a 4 istanti = 4 ore su 24**: in ERA5 `tp` è l'accumulo dell'ora
   precedente, quindi così si perde ~5/6 della pioggia giornaliera. Per gli accumuli
   (evento "piogge intense", soglia P99) servono tutte le 24 ore oppure `daily_sum`
   dal dataset daily-statistics.
3. **Manca z500**: il predittore sinottico causale del modello (PR-AUC 0.67→0.72 sul demo).
   Aggiungere dal dataset `reanalysis-era5-pressure-levels` (o daily-statistics):

```python
request_z500 = {
    "product_type": ["reanalysis"],
    "variable": ["geopotential"],
    "pressure_level": ["500"],
    "year": [year],                      # 1 anno per richiesta (limite di costo CDS)
    "month": [f"{i:02d}" for i in range(1, 13)],
    "day": [f"{i:02d}" for i in range(1, 32)],
    "daily_statistic": "daily_mean",     # collection: derived-era5-pressure-levels-daily-statistics
    "time_zone": "utc+00:00",
    "frequency": "1_hourly",
    "area": [60.0, -15.0, 35.0, 25.0],
    "data_format": "netcdf",
    "download_format": "unarchived",
}
```

Note positive della richiesta di gruppo: area europea e variabili extra (vento,
radiazione, nuvolosità) sono adatte al passo "dominio esteso + ConvLSTM"; griglia 1°
più grossolana della nostra (0.25°) ma sensata a scala continentale.
