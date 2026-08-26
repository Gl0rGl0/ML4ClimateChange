# Nota di verifica sui numeri del paper

> **Aggiornamento del 24 agosto 2026:** questa nota verifica i risultati storici
> disponibili prima del full tuning omogeneo. Il benchmark finale successivo e'
> documentato in
> [`../results/capitanata_full_tuning_20260824_103fbaf/`](../results/capitanata_full_tuning_20260824_103fbaf/).
> Il paper non va riallineato copiando selettivamente numeri da questa nota: le
> nuove tabelle devono usare lo snapshot finale come fonte unica.

**Data:** 2026-08-23 · **Oggetto:** `paper_heatwave_capitanata.tex` (commit `ca617b1`)
**Stato:** ✅ **CORRETTO NEL PAPER il 2026-08-23.** Tutti i problemi elencati sotto sono stati risolti;
questa nota resta come traccia di cosa è stato trovato, come è stato verificato e cosa è cambiato.

**Riepilogo degli interventi**

| Problema | Esito |
|---|---|
| 1. Tab. 4 e 5 con numeri del Po | Tab. 4 rifatta con i baseline Capitanata veri (nuovo script `baselines_capitanata.py`); Tab. 5 esplicitamente rietichettata come validazione sul bacino del Po |
| 2. Tab. 1 e 2 su 3 anni di test | Split reale (2022–2024) dichiarato in didascalia e in §4.1, che ora distingue due protocolli separati |
| 3. Colonna BSS di Tab. 3 dal Po | Colonna rimossa e sostituita dai BSS veri, discussi nel testo (negativi su probabilità non calibrate) |
| 4. Riga «+ Umidità Suolo» senza fonte | Rimossa: `swvl1` non è nel dataset Capitanata; il fatto è ora dichiarato |
| 5. Affermazioni non supportate dal codice | Corrette: tuning e bootstrap non più attribuiti ai benchmark, Platt al posto di «isotonica», soglia su test dichiarata |
| 6. Finestra ±15 spacciata per standard | Dichiarata come variante e quantificata (vedi riga in tabella più sotto) |
| 7. Baseline Capitanata mai calcolati | Prodotti: `baselines_capitanata.py` → `data/baselines_capitanata.log` |
| 8. Sezione «Limiti» assente | Aggiunta in coda alle conclusioni |

Questa nota non mette in discussione il lavoro svolto né la qualità del testo. Documenta due
disallineamenti tra ciò che il paper dichiara e ciò che gli esperimenti hanno effettivamente
misurato. Entrambi sono verificabili in pochi minuti da chiunque, ed entrambi si correggono
**senza rilanciare alcun run**: i numeri giusti esistono già negli artefatti del 3 agosto 2026.

---

## Problema 1 — Le Tabelle 4 e 5 riportano risultati del bacino del Po, non della Capitanata

**Cosa dice il paper.** La Tabella 4 (`tab:baselines`, riga 247) e la Tabella 5 (`tab:leadtime`,
riga 268) sono collocate nella sezione "Valutazione Critica" del caso di studio Capitanata e
lette come tali.

**Cosa dicono i dati.** Il run ufficiale sulla Capitanata (job SLURM 1828, `honest_eval.py`,
1h15 di calcolo, bootstrap 1000 repliche a blocchi annuali, log `data/eval_capitanata.log`)
misura, per il modello finale LogReg + z500 calibrata a LEAD +3 sul test 2018–2024:

| Metrica | Paper Tab. 4 | Capitanata reale (label PA) | Capitanata reale (label flat) |
|---|---|---|---|
| F1@0.5 | 0.665 | **0.116** (prec. 0.554 / rec. 0.065) | 0.712 |
| ROC-AUC | 0.967 | **0.799** | 0.975 |
| PR-AUC | 0.722 | **0.398** (no-skill 0.148) | 0.802 (no-skill 0.126) |
| BSS | +0.425 | **+0.184** | +0.435 |

I valori della Tabella 4 non corrispondono a nessuna delle due varianti Capitanata. Corrispondono
invece riga per riga alla tabella finale di `REVIEW.md` §8, che riporta la **demo sul bacino del
Po, test 2022–2023**. (la quinta, la riga LSTM, veniva dalla Tabella 1 Capitanata: la vecchia tabella era quindi un ibrido Po+Capitanata). Lo stesso vale per la Tabella 5 (lead-time): i valori 0.838/0.850,
0.665/0.613, 0.595/0.503, 0.566/0.454, 0.508/0.366 sono quelli di `REVIEW.md` §4.

**Riscontro interno al paper.** La Tabella 4 attribuisce al baseline *Majority* una PR-AUC di
**0.096**. La PR-AUC del majority coincide per definizione con la prevalenza della classe
positiva. Il paper dichiara però una prevalenza di **0.201** (riga 155). 0.096 è la prevalenza
del Po. La contraddizione è visibile senza uscire dal documento.

**Conseguenza sulle conclusioni.** Il paper conclude che le architetture di Deep Learning
"superano nettamente i modelli tabulari". Nella sua stessa Tabella 4 il risultato migliore è
però della Logistic Regression (PR-AUC 0.722) contro la LSTM (0.500). La conclusione contraddice
la tabella perché la tabella proviene da un altro esperimento.

---

## Problema 2 — Le Tabelle 1 e 2 sono calcolate su 3 anni di test, non su 7

**Cosa dice il paper.** §4.1 (riga 155): «Test Set: 2018–2024 (7 anni, 2.557 giorni, 1.311.741
istanze cella-giorno). Prevalenza reale del target y=1 nel test set = 0.201 (20.1%)».

**Cosa dicono i dati.** La prevalenza del target Perkins & Alexander, ricalcolata direttamente da
`data/era5land_capitanata_1950_2024.nc` sulle 513 celle di terra con climatologia stimata sul
solo train 1950–2010:

```
test 2018-2024   2557 giorni   prevalenza = 0.1482
test 2022-2024   1096 giorni   prevalenza = 0.2023
validation 2011-2017            prevalenza = 0.1072
train 1950-2010                 prevalenza = 0.0473
```

Il valore 0.201 dichiarato nel paper è quello del periodo **2022–2024**, non del 2018–2024. I
benchmark V1 e V2 sono quindi girati con il default `--val-end 2021` presente negli script
(`train_capitanata_models.py:413`, `train_capitanata_models_v2.py:435`), che sposta il test agli
ultimi 3 anni — i più caldi della serie. Il conteggio "2.557 giorni, 1.311.741 istanze"
(= 2557 × 513) descrive uno split che quei run non hanno usato.

Ne discende che anche la validation dichiarata 2011–2017 in realtà copriva 2011–2021.

---

## Problema 3 — La colonna BSS della Tabella 3 non è della Capitanata

Nell'ablation study (`tab:ablation`, riga 223) le prime due colonne sono corrette e verificate:

- **PR-AUC (PA)** 0.315 / 0.367 / 0.398 → coincide con `data/eval_capitanata.log`;
- **PR-AUC (Flat)** 0.732 / 0.752 / 0.802 → coincide con `data/eval_capitanata_flat.log`.

La colonna **BSS** (+0.088 / +0.364 / +0.425) proviene invece dalla demo Po. I BSS misurati sulla
Capitanata negli stessi run sono, su probabilità non calibrate, **negativi** per la label PA
(−0.762 / −0.925 / −0.883) e prossimi a zero per la label flat (+0.089 / +0.038 / +0.068). Dopo
calibrazione il BSS ufficiale PA è **+0.184**, non +0.425.

La riga è quindi mista: due colonne Capitanata e una colonna Po, il che la rende più difficile da
individuare rispetto a una tabella interamente sbagliata.

---

## Affermazioni metodologiche da allineare al codice

Verificate direttamente sugli script, indipendentemente dai due problemi sopra:

| Dichiarazione | Riscontro nel codice |
|---|---|
| §4.1: tuning via `PredefinedSplit` | 0 occorrenze di `PredefinedSplit`/`GridSearchCV` nei due script di benchmark: nessun tuning eseguito |
| §4.1: CI 95% via bootstrap 1000 repliche | 0 occorrenze di `bootstrap` nei benchmark; nessun CI compare nelle tabelle. Il bootstrap esiste solo in `honest_eval.py` |
| §5.4: calibrazione **isotonica** | Il codice usa `CalibratedClassifierCV(method="sigmoid")`, cioè Platt. Il paper stesso a §3.1 scrive correttamente "calibrazione di Platt" |
| Abstract: risultati «privi di *data leakage*» | L'`F1@Opt = 0.522` citato nell'abstract è ottenuto scegliendo la soglia sulle etichette di test (`train_capitanata_models_v2.py:414`) |
| §2.2: Perkins & Alexander «±15 giorni» | ✅ **RISOLTO nel paper il 2026-08-23.** Il CTX90pct standard usa 15 giorni **totali** (±7); il codice usa ±15 = 31 giorni. Quantificato: le due varianti concordano sul 97.9% dei campioni giorno-cella, prevalenza 0.148 (±15) vs 0.164 (±7), −9.9% di positivi. Abstract e §2.2 ora dichiarano la variante, ed è stato aggiunto il paragrafo «Scostamento dichiarato rispetto all'indice pubblicato» (pag. 3). Nessun run rifatto: non serviva |
| §6: la mappa web come componente del sistema | ✅ **RISOLTO il 2026-08-26.** Il generatore e il payload sono versionati. La dashboard usa gli score reali dei sei modelli della run finale, soglie validation-only, target test osservati e Z500 reale a t−3; non esegue inferenza nel browser |

---

## Come si sistema, senza rilanciare nulla

I numeri corretti sono già tutti disponibili. Due strade per le Tabelle 4 e 5:

1. **Rietichettarle** come «validazione metodologica preliminare sul bacino del Po (test
   2022–2023)», con una frase che spieghi il ruolo di benchmark controllato su cui la pipeline è
   stata sviluppata prima del trasferimento sul sito reale. Il paper torna corretto senza
   modificare un solo numero.
2. **Sostituirle** con i valori Capitanata di `data/eval_capitanata.log` e
   `data/eval_capitanata_flat.log`, che hanno anche gli intervalli di confidenza bootstrap
   (assenti dal paper attuale).

La seconda strada abbassa i numeri di copertina ma consente di raccontare il risultato
metodologicamente più interessante emerso dal progetto: **il divario fra PR-AUC 0.398 e 0.802
dipende dalla definizione di label, non dal sito**. Stessi dati, stesso modello, stesso split. La
label piatta usa un'unica soglia annuale e marca quasi solo giorni estivi, così che il modello la
indovina in parte riconoscendo la stagione; con la definizione P&A solo il 35% circa dei positivi
cade in JJA. È un risultato che il Po non permetteva di mostrare.

Per le Tabelle 1 e 2 basta dichiarare lo split realmente usato (test 2022–2024, 3 anni,
prevalenza 0.201) oppure rigenerarle con `--val-end 2017`.

---

## Artefatti di riferimento

- `data/eval_capitanata.log` — run ufficiale label PA, job SLURM 1828, con CI bootstrap
- `data/eval_capitanata_flat.log` — run ufficiale label flat, job SLURM 1830
- `data/capitanata_models_v2_eval.log` — tabella V2. **Il log del benchmark V1 non esiste in locale né nel repo**: sta solo sul cluster (`~/cesari/ml4climate/logs/`), quindi la Tabella 1 resta priva di artefatto verificabile
- `REVIEW.md` §4 e §8 — origine dei valori delle Tabelle 4 e 5 (demo Po)
- `PLANNING.md` — audit dell'11 agosto 2026, che aveva già segnalato lo scarto fra split
  dichiarato ed eseguito (P0.4) e la scelta della soglia sul test (P0.3)

---

## Appendice — provenienza delle figure (audit del 2026-08-23)

Delle 18 figure in `images/early_warning/`, solo **due** risultavano generate da un run
tracciabile sulla Capitanata: `reliability_capitanata.png` e `reliability_capitanata_flat.png`
(job SLURM 1828 e 1830, dichiarate nei rispettivi log).

Il caso più grave riguardava **l'unica figura presente nel paper**,
`models_comparison_benchmark.png`: è prodotta da `scratch/plot_model_comparison.py`, dove i
valori sono scritti a mano in una lista Python (`pr_auc = [0.461, 0.398, ...]`) e non letti da
alcun dato o log. Era una trascrizione manuale della Tabella 1, destinata a divergere in
silenzio da essa a ogni correzione. È stata **rimossa** dal paper: duplicava la tabella senza
aggiungere informazione.

Anche `capitanata_75y_temp_trend.png` e `z500_europe_synoptic_map.png` non hanno uno script che
le generi. La prima è stata sostituita da una versione rigenerata dai dati; la seconda non è
usata.

**Rimedio:** nuovo script `figures_capitanata.py`, che produce dal solo NetCDF e dalle etichette
quattro figure, senza alcun numero scritto nel codice:

| Figura | Cosa mostra |
|---|---|
| `fig_dominio.png` | le 513 celle di terra effettivamente usate, con la $T_{max}$ media estiva |
| `fig_trend_75y.png` | evoluzione della $T_{max}$ 1950–2024, tendenza +0.23 °C/decennio |
| `fig_stagionalita_target.png` | distribuzione mensile dei positivi con le due label: l'82% della label piatta cade in luglio-agosto contro il 35% in JJA della P&A |
| `fig_shift_prevalenza.png` | prevalenza annuale del target, con le bande train/val/test |

Il paper ne contiene ora cinque: le quattro rigenerate più il reliability diagram del run
ufficiale. Tutte rifacibili con un comando.

---

## Revisione indipendente (2026-08-23, modello Fable 5)

Le correzioni sopra sono state sottoposte a un revisore avversariale incaricato di smontarle.
Esito: l'accusa iniziale è confermata, ogni numero nuovo ricalcolato dai dati grezzi è risultato
esatto, e i due nuovi script sono allineati alla costruzione dei campioni di `honest_eval.py`
(nessun off-by-one negli indici della persistenza). Sono però emersi **sei difetti**, tutti
corretti subito dopo e verificati numericamente in proprio:

| Difetto | Correzione |
|---|---|
| La frase sulla *leave-cells-out* diceva che la PR-AUC «sale a 0.252 contro 0.398»: 0.252 è più basso, e i due valori non sono confrontabili perché la verifica spaziale gira su tutto il 1950–2024 (`honest_eval.py:377` impila train e test) | Riscritta col confronto corretto rispetto ai rispettivi no-skill: prevalenza 0.062 contro 0.148, guadagno 4.0× contro 2.7× |
| Tabella lead-time (Po): la riga +3 valeva 0.665, dal modello **con** z500, mentre le altre righe venivano dallo sweep **senza** z500 | Riga +3 riportata a 0.644, uplift +0.031; didascalia che dichiara la serie omogenea |
| Didascalia stagionalità: «nessun evento da ottobre a maggio» | Falso: maggio 0.37%, ottobre 0.01%. Lo zero vale da novembre ad aprile |
| «appena il 35% in giugno–agosto» | Valore esatto 35.8% |
| Didascalia persistenza: «no-skill 0.148 a ogni orizzonte» | A +10 vale 0.1466; ora dichiarato l'intervallo |
| Didascalia reliability: «sotto-prevede sistematicamente» | Oltre p≈0.55 la curva si inverte; ora circoscritto al tratto di bassa probabilità |

Il revisore ha inoltre segnalato un problema **preesistente** e mai notato: il paper descriveva la
label piatta come «≥3 giorni consecutivi», mentre il codice marca solo dal terzo giorno in avanti.
Le due label differiscono quindi per soglia **e** per convenzione di marcatura (con la marcatura
per sequenza intera i positivi salirebbero del 37.7\% e la prevalenza da 0.126 a 0.158). La §2.2
ora lo dichiara.
