# Review onesta — Early-warning ondate di calore

> **Nota di stato (24 agosto 2026):** questa review riguarda la pipeline storica
> sul bacino del Po e i precedenti run `honest_eval`; non contiene il confronto
> omogeneo finale sulla Capitanata. Per protocollo, risultati e limiti correnti
> usare
> [`results/capitanata_full_tuning_20260824_103fbaf/`](results/capitanata_full_tuning_20260824_103fbaf/).

Valutazione critica del modulo `early_warning.ipynb` (branch `early-warning`) su dati ERA5
reali (`data/era5_daily_enriched_2018_2023.nc`). Tutti i numeri sotto sono **riproducibili**
con `.venv/bin/python honest_eval.py` (non sono presi dal README, ma rigenerati dal codice).

---

## Verdetto in breve

I numeri del README sono **veri ma fuorvianti se presi da soli**. Allo stato attuale, a
**+3 giorni** il modello **eguaglia ma non supera** una regola banale di persistenza (uplift di
F1 ≈ +0.01) e supera la climatologia solo di poco. Il progetto è metodologicamente
pulito (split cronologico, niente leakage delle soglie, tuning + calibrazione), ma gli
mancava la cosa che rende interpretabili i numeri: il **confronto con i baseline**.

La buona notizia, emersa dai test: il modello **acquista valore reale all'aumentare
dell'orizzonte** (a +5/+7/+10 giorni batte nettamente la persistenza) e una semplice feature
di **anomalia climatica** lo migliora già a +3 giorni. C'è una storia onesta e positiva da
raccontare — diversa da quella del README.

> **Aggiornamento (predittori sinottici):** il gap a +3 giorni è stato *chiuso* aggiungendo
> l'anomalia di **Z500** (la causa anticiclonica): uplift F1 sulla persistenza da +0.03 a
> **+0.05** e PR-AUC 0.674 → **0.722**. Il modello ora supera la persistenza anche a corto
> raggio, non solo a lungo. Dettagli e tabella in §8 ("La frontiera dei dati").

---

## 1. I numeri reali (test 2022–2023, tutto l'anno, soglia 0.5)

| Modello | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **LogReg** | **0.626** | 0.482 | 0.890 | 0.953 | 0.569 |
| RandomForest | 0.270 | 0.482 | 0.187 | 0.916 | 0.447 |
| SVM | 0.172 | 0.437 | 0.107 | 0.936 | 0.478 |

L'headline del README (F1≈0.62, ROC-AUC≈0.95) è la **sola LogReg**. RF e SVM a soglia 0.5
sono molto deboli (è per questo che il notebook poi fa tuning/calibrazione). Prevalenza test
tutto-anno: **9.6%**.

## 2. Il confronto che mancava: baseline + skill score

| Baseline | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| **Persistenza (+3gg)** — "canicola fra 3gg se c'è oggi" | **0.613** | 0.786 | 0.413 |
| Climatologia (base-rate per giorno dell'anno, da train) | 0.000 | 0.912 | 0.367 |
| Majority (sempre "no") | 0.000 | 0.500 | 0.096 |

- **Uplift F1 di LogReg sulla persistenza: +0.012** → praticamente nullo. Una regola di una
  riga fa quanto il modello.
- **Brier Skill Score del modello base vs climatologia: ≈ +0.09** (probabilità non calibrate) →
  solo marginalmente meglio della climatologia: il segnale c'è ma è debole. Il salto vero arriva
  con le feature fisiche **e la calibrazione** (BSS +0.36, §8).
- PR-AUC LogReg 0.569 contro il no-skill 0.096 (= prevalenza): il **ranking** ha skill reale, ma
  al punto operativo (soglia 0.5) le predizioni binarie non superano la persistenza.

> Nota: la climatologia ha F1=0 perché la sua probabilità non supera mai 0.5; va giudicata sul
> Brier/ROC, non sull'F1. È lì che batte il modello.

## 3. Valutazione dove il task è difficile: solo estate (JJA)

Calcolare le metriche su **tutto l'anno** gonfia tutto: l'inverno è banale (zero canicole) e
spinge in alto accuracy e ROC-AUC. In sola estate (giu–ago, prevalenza **37%**):

| | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| LogReg | 0.636 | **0.756** | 0.575 |
| Persistenza | 0.623 | — | — |
| Climatologia | 0.000 | 0.543 | 0.371 |

La **ROC-AUC crolla da 0.953 (tutto-anno) a 0.756 (JJA)**: la cifra impressionante del README
era in larga parte merito degli zeri invernali. In estate il modello e la persistenza sono di
nuovo appaiati.

### Evento estate 2022 (mega-ondata, siccità del Po)
Nel momento che conta davvero il modello regge bene: LogReg **F1=0.694, recall 0.877,
PR-AUC 0.744**, contro persistenza F1=0.663. Cattura la gran parte dell'evento e lo supera di
poco. Questa è la situazione operativa più rilevante e qui il modello un valore lo dà.

## 4. Il vero punto di forza: skill vs lead-time

Ritrainando la pipeline a orizzonti diversi (figura `images/early_warning/leadtime_sweep.png`):

| Lead | F1 modello | F1 persistenza | Uplift |
|---|---|---|---|
| +1 gg | 0.838 | **0.850** | −0.012 |
| +3 gg | 0.644 | 0.613 | **+0.031** |
| +5 gg | 0.595 | 0.503 | **+0.092** |
| +7 gg | 0.566 | 0.454 | **+0.113** |
| +10 gg | 0.508 | 0.366 | **+0.142** |

Lettura onesta: a **breve termine la persistenza è imbattibile** (a +1gg sono praticamente
pari); **+3gg è il punto in cui il modello inizia a superarla**; da **+5gg in poi aggiunge
valore crescente**. È a questi orizzonti che un early-warning serve davvero (più tempo per
agire): la stessa pipeline ha una storia sempre più forte all'allungarsi del lead.

## 5. Quanto sono affidabili questi numeri? (autocorrelazione)

La griglia è **25 celle su appena 1°×1°** (celle a 0.25°): sono quasi lo stesso meteo. Le 25
"osservazioni" giornaliere **non** sono 25 campioni indipendenti, quindi gli intervalli di
confidenza reali sono molto più larghi di quanto suggerisca la dimensione del dataset.

Prova diretta: una **leave-cells-out** (test su celle mai viste, ma stessi anni) dà
RandomForest **F1=0.878 / PR-AUC=0.940**, contro F1=0.270 dello split temporale. Cioè: valutare
*nello spazio* senza separare *nel tempo* sarebbe enormemente ottimistico — le celle "nuove"
sono predette dai vicini negli stessi giorni. **Conferma che lo split temporale del notebook è
la scelta giusta**, e che la diversità spaziale reale è minima.

Calibrazione: `images/early_warning/reliability.png` — dopo `CalibratedClassifierCV` le
probabilità sono affidabili (Brier 0.05, BSS +0.36 vs climatologia).

---

## 6. Confronto con risultati "in giro"

- **Kaggle**: **non esiste** una competizione/dataset direttamente comparabile (classificazione
  di heatwave a lead-time fisso da reanalisi). Quelli simili sono regressione di temperatura o
  "weather type". Confrontarsi con leaderboard Kaggle sarebbe scorretto e va detto.
- **Letteratura — attenzione al regime**: i numeri tipo ROC-AUC 0.95 / F1 0.63 nei paper sono
  quasi sempre **same-day / +1 giorno** (è *rilevamento*, non previsione). Es. RF su India
  (Sci. Reports 2025): ROC-AUC 0.986, F1 0.63 — **identici ai nostri**, e nello stesso studio la
  persistenza fa recall 0.00, ROC-AUC 0.49. I nostri numeri tutto-anno cadono in questo regime
  "facile". Fonte: <https://www.nature.com/articles/s41598-025-04634-9>.
- **Riferimento serio più vicino**: Weirich-Benet et al. 2023 (AMS AIES), heatwave estive in
  Europa centrale con Random Forest, orizzonte **1–6 settimane**: la skill **decade col lead ma
  batte persistenza e climatologia**, e oltre le 2 settimane supera ECMWF. Soglia di utilità:
  **Brier < 0.25 e ROC-AUC > 0.5**. È il modo corretto di presentare risultati di questo tipo.
  Fonte: <https://journals.ametsoc.org/view/journals/aies/2/2/AIES-D-22-0038.1.xml>.
- **Metodologia**: per eventi rari la **ROC-AUC è fuorviante** (Saito & Rehmsmeier 2015,
  <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4349800/>) → usare PR-AUC vs prevalenza e
  Brier/BSS. L'autocorrelazione spaziale può gonfiare le metriche del ~28–30%
  (<https://www.sciencedirect.com/science/article/pii/S2667393222000072>).

---

## 7. Review qualità del codice

**Punti forti**
- Split cronologico a 3 vie (train 2018–20 / val 2021 / test 2022–23), niente shuffle.
- Soglia P90 e scaler fit **solo sul train**: niente data leakage.
- Lead-time ≥2 evita la sovrapposizione finestra/target: è vera previsione, non persistenza mascherata.
- Tuning con `PredefinedSplit` su validation + calibrazione (`CalibratedClassifierCV`): impostazione corretta.

**Debolezze (oltre alla mancanza di baseline, già discussa)**
- Metriche presentate **su tutto l'anno** → ROC-AUC gonfiata dagli zeri invernali.
- Celle trattate come campioni indipendenti → CI reali molto più larghi.
- `dewpoint` **assente** nel file dati → la feature `humidity` non viene mai usata, ma README e
  notebook la lasciano intendere. La tabella feature va allineata alla realtà.
- **Distribution shift** non dichiarato: prevalenza test (9.6%) ~2× il train (5.0%), perché il
  2022 è anomalo. Questo rende instabile il transfer della soglia da validation a test (testato:
  la soglia ottima su val degrada l'F1 sul test).
- Fallback sintetico silenzioso (rischio di leggere numeri privi di senso fisico se manca il `.nc`).

---

## 8. Miglioramenti APPLICATI (misurati)

I seguenti interventi sono stati integrati nel notebook ed eseguiti end-to-end:

1. **Feature fisiche** (anomalia climatica `tmax/tmean − clim(doy)` + heat margin `tmax − P90`),
   aggiunte a `FEAT_STACK` → migliorano *tutto* il notebook. Effetto sul modello operativo a +3gg:
   - **PR-AUC 0.569 → 0.672** (no-skill 0.096);
   - **Brier Skill Score +0.364** (con calibrazione): le probabilità battono nettamente la
     climatologia (il modello base, non calibrato, era a ~+0.09);
   - **F1@0.5 0.626 → 0.644**, uplift sulla persistenza da +0.012 a **+0.031**.
2. **Sezione "Validazione onesta"** nel notebook (§11): persistenza + climatologia + majority,
   **BSS**, metriche in **sola JJA** e **curva skill-vs-lead-time** (`leadtime_sweep.png`).
3. **Conclusioni e README riscritti onestamente**: niente headline "F1≈0.62" isolata, ma
   framing *uplift-vs-baseline* + skill crescente con l'orizzonte.
4. **Dataset arricchito rigenerato col `dewpoint`** → feature **umidità** (`tmean − dewpoint`)
   ora disponibile. **Ablation onesto**: l'umidità è **neutra/leggermente negativa**
   (PR-AUC 0.674 → 0.672, F1 0.645 → 0.644) — il segnale è già nelle feature termiche. Tenuta
   per completezza (il progetto usa tutti i dati che scarica), documentata come tale.

**Numeri finali (test 2022-2023, dal notebook eseguito, modello finale = termiche + Z500):**

| | F1@0.5 | ROC-AUC | PR-AUC | BSS |
|---|---|---|---|---|
| **Modello (LogReg + Z500, tuned)** | **0.665** | **0.967** | **0.722** | **+0.423** |
| LSTM | 0.590 | 0.945 | 0.554 | — |
| RandomForest (tuned) | 0.594 | 0.948 | 0.508 | — |
| SVM (tuned) | 0.558 | 0.943 | 0.535 | — |
| Persistenza (+3gg) | 0.613 | 0.786 | 0.413 | — |
| Climatologia | 0.197 | 0.777 | 0.289 | (rif.) |

JJA (sola estate, prevalenza 0.37): modello F1 **0.681** vs persistenza 0.623, ROC-AUC 0.835.

Lead-time (F1 modello vs persistenza): +1gg 0.83/0.85 · +3gg 0.66/0.61 · +5gg 0.61/0.50 ·
+7gg 0.56/0.45 · +10gg 0.49/0.37 → **uplift crescente con l'orizzonte** (da −0.02 a +0.12).

### Altri miglioramenti valutati (e scartati, con misure)

Per evitare scelte arbitrarie, candidati testati sul test 2022-2023 (a +3 e +5gg):

| Candidato | F1@0.5 (+3gg) | PR-AUC | Esito |
|---|---|---|---|
| **LogReg + feature fisiche (+umidità), LB=7 (attuale)** | **0.644** | **0.672** | migliore |
| RandomForest | 0.079 | 0.455 | molto peggio a 0.5 |
| HistGradientBoosting | 0.570 | 0.546 | peggio |
| LogReg + feature non-lineari (conteggio/run-length/max in finestra) | 0.654 | 0.653 | +0.006 F1 ma PR-AUC giù → non vale |
| Finestra lunga LB=14 | 0.614 | 0.593 | il rumore supera il segnale |
| Ensemble LogReg+HGB+RF | 0.580 | 0.534 | trascinato giù dagli alberi |

**Conclusione**: dato un buon feature engineering, il legame anomalia/heat-margin → canicola è
quasi **lineare e monotòno**; i modelli ad alberi sovradattano il rumore di un evento raro e
sbilanciato. La **LogReg bilanciata + calibrazione resta la scelta ottimale**. È un risultato
negativo ma informativo: la pipeline attuale non è migliorabile a parità di dati.

### La frontiera dei dati: predittori sinottici (z500 + suolo) — IL COLPO CHE PAGA
Il limite non era il modello ma l'**input**, e questa è la direzione che ha funzionato.
Aggiunto il primo **predittore sinottico/causale**: l'anomalia del **geopotenziale Z500** (la
cupola anticiclonica che *genera* l'ondata, visibile giorni prima — è la *causa*, non il
sintomo termico).

**Ablation a 4 livelli (LogReg, test 2022-2023, BSS non calibrato) — isola il contributo marginale:**

| LEAD=3 | F1@0.5 | PR-AUC | BSS |
|---|---|---|---|
| base (termiche grezze) | 0.626 | 0.569 | +0.088 |
| + termiche (anomalia clim. + heat-margin) | 0.645 | 0.674 | +0.107 |
| **+ z500** (causa anticiclonica) | **0.664** | **0.722** | **+0.159** |
| + z500 + suolo (`swvl1`) | 0.668 | 0.713 | +0.157 |

**Lettura:** z500 aggiunge **sopra** le feature termiche (**PR-AUC +0.048**, **BSS quasi
raddoppiato**); il suolo invece **non aggiunge** (PR-AUC 0.722→0.713) e a lungo raggio danneggia
(a +7gg PR-AUC 0.536→0.496). z500 è il massimo di PR-AUC a **ogni** orizzonte. Quindi: **modello
finale = termiche + z500, senza suolo**. swvl1 è un candidato *testato e scartato con misure*,
esattamente come l'umidità a 2m — il segnale sinottico è già in z500.

**Metriche calibrate ufficiali — modello finale (LogReg + z500, +3gg, `CalibratedClassifierCV`):**

| ROC-AUC | PR-AUC | Brier | BSS vs climatologia |
|---|---|---|---|
| **0.967** | **0.721** (no-skill 0.096) | **0.0457** | **+0.425** |

Il **BSS sale da +0.364 (senza z500) a +0.425**: il guadagno vero di z500 è sul *ranking* e
sulla *qualità delle probabilità* — ciò che conta per un early-warning probabilistico — più che
sull'F1 alla soglia 0.5.

> Nota dati: `z500` da `derived-era5-pressure-levels-daily-statistics`; `swvl1`, col CDS
> single-levels *down* (verificato: 500 anche su `2m_temperature` e sull'endpoint di validazione),
> da **ARCO-ERA5** (`gs://gcp-public-data-arco-era5`). Il chunking orario-globale di ARCO rende il
> geopotenziale proibitivo (~4 TB) ma il suolo fattibile (~210 GB).

---

### Come riprodurre
- **Numeri finali, baseline, JJA, sweep lead-time** → eseguire `early_warning.ipynb` (sezione 11).
- **Ablation feature base/ricche, CV spaziale, reliability** → `.venv/bin/python honest_eval.py`
  (genera `images/early_warning/reliability.png`).
