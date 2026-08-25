# Piano di completamento — ML4ClimateChange / AI4WATER

> **Aggiornamento del 24 agosto 2026:** la parte sperimentale principale di
> questo piano e' stata eseguita. Il full tuning omogeneo finale e il relativo
> stato della consegna sono documentati in
> [`results/capitanata_full_tuning_20260824_103fbaf/`](results/capitanata_full_tuning_20260824_103fbaf/).
> Questo file resta l'handoff storico e il vincolo di scope; per numeri e prossimi
> passi correnti prevale lo snapshot finale.

> Stato fotografato il **2026-08-11**, branch `early-warning`, commit iniziale di
> riferimento `5cf239c`.
>
> Questo documento è un handoff operativo per un altro agente AI o per una futura
> sessione di lavoro. Non autorizza automaticamente modifiche metodologiche, nuove
> feature, nuovi dataset o nuovi modelli. Dove compare **DECISIONE UMANA**, il lavoro
> deve fermarsi finché il gruppo non ha scelto esplicitamente.

## 1. Obiettivo e limite di scope

L'obiettivo non è trasformare il progetto in un prodotto industriale né aggiungere
tecniche sofisticate. L'obiettivo è arrivare a una consegna universitaria:

1. coerente con la proposta scelta;
2. metodologicamente valida;
3. riproducibile nei limiti ragionevoli dei dati climatici non versionabili;
4. comprensibile a un docente senza dover ricostruire la storia della repository;
5. sostenuta da risultati ottenuti con un unico protocollo sperimentale dichiarato.

La consegna storica, recuperabile dal branch `main` come
`Proposte_Progetti_ML_DM.pdf`, specifica per la **Proposta 6 — Progetti aperti / Open
Data Climatici** un task esplorativo libero basato su dati reali. Le linee guida
generali chiedono di applicare i concetti del corso, principalmente con
scikit-learn; una LSTM semplice è facoltativa.

Il progetto soddisfa già concettualmente questi requisiti. Non è necessario:

- aggiungere altre architetture deep learning;
- creare un servizio real-time;
- sviluppare MLOps, API, dashboard o deploy cloud;
- scaricare nuove famiglie di dati;
- dimostrare valore operativo presso un vero consorzio irriguo;
- ottenere prestazioni superiori a ogni baseline a tutti i costi.

È invece necessario rendere corretto e coerente ciò che è già presente.

## 2. Regole vincolanti per chi esegue il piano

### 2.1 Interventi consentiti senza nuova approvazione

Un agente può procedere autonomamente solo con interventi che non cambiano il caso
d'uso approvato:

- correggere bug certi e leakage;
- rendere train/validation/test coerenti con quanto dichiarato;
- aggiungere test minimi per impedire regressioni;
- correggere dipendenze mancanti e comandi non funzionanti;
- allineare README, report, notebook e log ai risultati realmente ottenuti;
- aggiungere metadati di riproducibilità ai run;
- rimuovere o marcare chiaramente affermazioni non supportate;
- rigenerare risultati usando esclusivamente feature e modelli già approvati.

Anche in questi casi, se una correzione cambia la definizione del target o rende
necessario rigenerare tutte le metriche ufficiali, l'agente deve prima mostrare al
gruppo l'impatto atteso e ottenere conferma.

### 2.2 Interventi che richiedono approvazione umana esplicita

Non implementare automaticamente:

- nuove feature meteorologiche o climatiche;
- nuovi dataset o nuove API;
- nuove architetture ML/DL;
- nuove definizioni di ondata di calore;
- restrizioni stagionali del target;
- cambi del perimetro geografico che richiedono nuove sorgenti esterne;
- sostituzione del task di classificazione con regressione o forecasting numerico;
- trasformazione della mappa in un'applicazione operativa;
- rimozione definitiva di file o pipeline legacy;
- aggiunta di una licenza al repository, che è una scelta dei proprietari.

Le feature V2 già presenti — slope termiche, slope Z500 e architetture attention —
non sono automaticamente considerate parte della consegna ufficiale solo perché il
codice esiste. Prima di mantenerle nel benchmark finale serve una decisione del
gruppo.

### 2.3 Feature set bloccato fino a decisione diversa

Per i run di correzione usare al massimo il set già consolidato:

- `tmax`, `tmin`, `tmean`;
- escursione `tmax - tmin`;
- anomalia climatologica di `tmax` e `tmean`;
- `heat_margin` rispetto alla soglia del target;
- stagionalità `sin(doy)`, `cos(doy)`;
- anomalia regionale `z500`, perché è già parte centrale del progetto attuale.

Non aggiungere senza approvazione: precipitazione, vento, radiazione, umidità del
suolo, dewpoint/umidità, indici di siccità, forecast ECMWF, slope, accumuli, proxy
idrometrici o altre variabili.

## 3. Stato attuale da conoscere prima di intervenire

La repository contiene più narrazioni sperimentali sovrapposte.

| Artefatto | Dominio e protocollo effettivo | Stato |
|---|---|---|
| `early_warning.ipynb` | Po, griglia 5×5, 2018–2023, P90 piatto, test 2022–2023 | Eseguito integralmente; 18 celle di codice eseguite e nessun errore memorizzato |
| `REVIEW.md` | Principalmente review del notebook Po/demo | Metodologicamente utile, ma non è la review del benchmark Capitanata recente |
| `honest_eval.py` | Ablation, baseline, calibrazione e CI; supporta Po e Capitanata | È la base più solida per la valutazione, con alcune incongruenze descritte sotto |
| `train_capitanata_models.py` | Benchmark V1 Capitanata, 6 modelli, default test 2022–2024 | Non usa davvero la validation e non fa tuning; log V1 non disponibile localmente |
| `train_capitanata_models_v2.py` | Benchmark V2, slope e attention, default test 2022–2024 | F1 ottimizzato direttamente sul test; risultati non validi come test finale |
| `RESULTS.md` | Mescola risultati V1/V2 con lo split ufficiale dichiarato 2018–2024 | Non coerente con i default e con alcuni numeri del testo |
| `map_visualization.html` | Mappa web Capitanata/Z500 | Non funziona senza `data/capitanata_map_data.js`, assente e senza generatore |
| `early_warning_train.py` / `early_warning_analyze.py` | Pipeline legacy basata su `temperature`/`precipitation` | Non allineata ai file Capitanata attuali e con bug nel ramo dati reali |

Nel workspace verificato mancano:

- `data/era5land_capitanata_1950_2024.nc`;
- `data/gargano/`;
- `data/z500/`;
- `data/capitanata_map_data.js`;
- `logs/capitanata_models_eval.log`;
- modelli Capitanata salvati e pipeline di inferenza.

La cartella `data/` locale occupa circa 32 MB, non gli ~815 MB dichiarati nel
README. I file completi potrebbero essere sul cluster, ma non sono verificabili nel
workspace corrente.

## 4. Registro completo dei problemi

### P0 — Problemi che invalidano o rendono ambigui i risultati ufficiali

#### P0.1 — Finestra Perkins & Alexander errata

**Evidenza**

- `code/heatwave/labels.py` usa `window=15`.
- La selezione è `dist <= window`, quindi prende ±15 giorni: 31 giorni totali.
- Il CTX90pct attribuito a Perkins & Alexander usa una finestra centrata di 15
  giorni totali, cioè ±7 giorni.

**Impatto**

Tutte le soglie, label, prevalenze e metriche indicate come “Perkins & Alexander”
sono riferite a una variante a 31 giorni, non all'implementazione standard citata.

**Correzione minima proposta — DECISIONE UMANA**

Scelta raccomandata: implementare il CTX90pct con finestra totale di 15 giorni e
rinominare il parametro per eliminare l'ambiguità, per esempio:

```python
def doy_percentile_climatology(..., window_radius: int = 7):
    ...
    sample = train.isel(time=np.flatnonzero(np.asarray(dist) <= window_radius))
```

Alternativa: mantenere ±15, ma chiamare sempre il target “variante CTX90pct con
finestra di 31 giorni” e non “Perkins & Alexander 2013” senza qualificazione.

**Criterio di accettazione**

- La documentazione e il codice dichiarano la stessa finestra.
- Un test automatico verifica che per un giorno non di bordo vengano selezionati 15
  giorni di calendario per anno, non 31.
- Tutti i risultati PA vengono rigenerati dopo la scelta.

#### P0.2 — PA e P90 piatto marcano diversamente i giorni dello stesso evento

**Evidenza**

- `heatwave_mask()` retro-marca tutti i giorni di una sequenza valida.
- Il ramo `flat` in `honest_eval.py`, nel notebook e nelle pipeline legacy usa:

```python
heatwave[2:] = hot[2:] & hot[1:-1] & hot[:-2]
```

Questa formula marca solo il terzo giorno e i successivi; i primi due giorni di una
sequenza restano negativi.

**Impatto**

Il confronto PA/flat non isola l'effetto della soglia stagionale: cambia anche la
semantica dei giorni evento.

**Correzione minima**

- Riutilizzare `heatwave_mask()` anche per la label piatta.
- Centralizzare la costruzione delle label per evitare tre implementazioni diverse.
- Se si vuole mantenere la label storica del Po, chiamarla esplicitamente
  `flat_legacy` e non confrontarla come se differisse solo per la soglia.

**Criterio di accettazione**

- Una run calda di lunghezza 2 produce zero positivi.
- Una run di lunghezza 3 produce tre positivi.
- Una run di lunghezza 5 produce cinque positivi.
- PA e flat usano la stessa funzione di identificazione delle run.

#### P0.3 — Leakage della soglia nel benchmark V2

**Evidenza**

`train_capitanata_models_v2.py` chiama
`find_optimal_threshold(yte, sc)`: la soglia è scelta sulle etichette test.

**Impatto**

Gli `F1@Opt` e `Th.Opt` pubblicati non stimano la generalizzazione. Non devono essere
usati come risultato finale né confrontati con F1 a soglia fissa di V1.

**Correzione minima**

- Costruire esplicitamente `X_val`, `y_val`.
- Scegliere una soglia per modello solo su validation 2011–2017.
- Bloccare la soglia.
- Applicarla una sola volta al test 2018–2024.
- Mantenere anche metriche threshold-free come PR-AUC e ROC-AUC.

**Criterio di accettazione**

Nessuna funzione di tuning, model selection, calibrazione o threshold selection deve
ricevere `y_test`.

#### P0.4 — Split dichiarato e split eseguito non coincidono

**Evidenza**

- README/RESULTS dichiarano train 1950–2010, validation 2011–2017, test 2018–2024.
- V1 e V2 hanno `--val-end 2021` come default.
- I comandi di riproduzione non specificano `--val-end 2017`.
- La prevalenza 0.201 del benchmark differisce dalla prevalenza 0.148 della
  valutazione Capitanata dichiarata ufficiale.

**Correzione minima**

- Impostare `val_end=2017` come default in tutti gli script Capitanata ufficiali.
- Stampare e salvare sempre primo/ultimo anno di train, validation e test.
- Aggiungere assert sui confini.
- Correggere tutti i comandi README/RESULTS specificando comunque gli argomenti,
  senza affidarsi ai default.

**Criterio di accettazione**

Il log ufficiale deve indicare chiaramente:

```text
train: 1950-01-01 .. 2010-12-31
validation: 2011-01-01 .. 2017-12-31
test: 2018-01-01 .. 2024-12-31
```

#### P0.5 — Il dominio non coincide con il CID della Capitanata

**Evidenza**

- Il download usa il box `[N 43, W 14, S 40, E 17.5]`.
- La pipeline conserva tutte le 513 celle di terra del box.
- Quel dominio copre un'area terrestre dell'ordine di 45–50 mila km².
- Il Capitanata Coastal Irrigation District ufficiale copre circa 4.410 km² attorno
  a Foggia.
- La costante `GARGANO_BOX` in `labels.py` non viene usata per filtrare il dataset.

**Impatto**

I risultati attuali descrivono un'ampia parte dell'Italia meridionale, non il solo
distretto irriguo. Chiamarli “risultati del CID” è impreciso.

**Possibili soluzioni — DECISIONE UMANA**

1. **Raccomandata:** applicare un poligono ufficiale del CID alle celle ERA5-Land.
2. Usare un bounding box proxy più stretto e dichiararlo esplicitamente.
3. Conservare il box ampio, rinominando il caso “Italia meridionale / area vasta
   attorno alla Capitanata”, senza rivendicare rappresentatività del CID.

Non scaricare shapefile o nuove fonti senza approvazione del gruppo.

**Criterio di accettazione**

- Il metodo di selezione spaziale è documentato.
- Il numero di celle e la superficie approssimata sono riportati.
- Una figura mostra il dominio rispetto al CID o dichiara chiaramente che è un proxy.

### P1 — Problemi importanti di coerenza e riproducibilità

#### P1.1 — Benchmark V1/V2 privi di vera validation

V1/V2 saltano gli anni tra train e test, ma non costruiscono un validation set usato
per tuning o selezione. I parametri sono fissi; solo la LogReg usa calibrazione
interna. Il README attribuisce invece ai benchmark `GridSearchCV` e
`PredefinedSplit`, che appartengono al notebook Po.

**Fix minimo:** o si implementa un tuning piccolo e coerente sulla validation, oppure
si rimuove la parola “tuning” dai risultati Capitanata. Non ampliare le griglie oltre
quelle già presenti nel notebook senza motivo.

#### P1.2 — Confronto non omogeneo dei modelli

- LogReg è calibrata, alberi no, SVM usa la propria probabilità, reti neurali no.
- I modelli vedono subset di training diversi: 100k campioni per molti modelli, 20k
  per SVM.
- Il test è completo, ma la dipendenza tra giorni e celle non è riflessa nelle righe
  della tabella.

**Fix minimo:** usare gli stessi ID campione per tutti i modelli compatibili; indicare
chiaramente l'eccezione SVM; confrontare soprattutto PR-AUC sul test e F1 con soglia
scelta su validation. Calibrare soltanto il modello operativo se non è necessario
calibrare tutti.

#### P1.3 — Risultati e testo non coincidono

Correggere almeno:

- “5 modelli” contro 6 righe;
- LSTM PR-AUC 0.485/recall 86.6% nel testo contro 0.500/88.7% in tabella;
- “LSTM vince su tutte le metriche”, falso perché CNN ha recall maggiore;
- “86 canicole su 100”, mentre il recall è su campioni giorno-cella;
- “Z500 migliora tutte le architetture”, non dimostrato dall'ablation attuale;
- “tutti i modelli superano recall 80% a soglia 0.25–0.30”, non supportato;
- “pressione Z500”: usare “geopotenziale” o “altezza geopotenziale a 500 hPa”.

#### P1.4 — Le dichiarazioni V2 non corrispondono al codice

Il docstring V2 promette:

- accumulo termico cumulativo;
- proxy idrometrici;
- multi-head self-attention.

Il codice implementa differenze a tre giorni, escursione termica e attention a testa
singola. Inoltre V2 non dimostra un miglioramento netto: PR-AUC ResNet 0.469 è
inferiore a PR-AUC LSTM V1 0.500, mentre `F1@Opt` è contaminato dal test leakage.

**Fix minimo — DECISIONE UMANA:** escludere V2 dalla consegna ufficiale e mantenerla
come esperimento opzionale è preferibile all'aggiunta di altro codice per far
corrispondere il docstring.

#### P1.5 — Metriche per giorno-cella scambiate per metriche per evento

Il dataset considera ogni coppia giorno-cella come campione. Precision e recall non
contano ondate distinte.

**Fix minimo:** cambiare la terminologia in tutta la documentazione: “recall dei
giorni-cella positivi”.

**Estensione opzionale — DECISIONE UMANA:** aggiungere una metrica per evento solo se
serve alla presentazione. Prima bisogna definire formalmente quando un evento è
“rilevato” e come unire eventi simultanei tra celle. Non improvvisare questa metrica.

#### P1.6 — Target tutto-anno e rilevanza irrigua

Il target relativo può identificare periodi eccezionalmente miti anche fuori dalla
stagione irrigua. Il paper CTX90pct calcola soglie annuali ma analizza tipicamente la
stagione calda.

**DECISIONE UMANA:**

- mantenere target e metriche tutto-anno, affiancando JJA come analisi principale; oppure
- limitare esplicitamente il target/valutazione a una stagione agricola approvata.

Scelta minima raccomandata: non cambiare il target senza approvazione; riportare sia
tutto-anno sia JJA e spiegare la differenza.

#### P1.7 — Provenienza insufficiente dei risultati

`data/capitanata_models_v2_eval.log` contiene solo la tabella. Mancano comando,
commit, date, ambiente, seed, split, feature, celle e configurazione hardware.

**Fix minimo:** ogni run ufficiale deve produrre:

- `run_metadata.json`;
- `metrics.csv` o JSON;
- log testuale completo;
- eventuali figure derivate automaticamente dai dati, non da liste trascritte a
  mano in `scratch/plot_*.py`.

#### P1.8 — Seed PyTorch assente nei benchmark Capitanata

V1/V2 impostano il seed NumPy ma non `torch.manual_seed`; il DataLoader e i pesi
iniziali non sono riproducibili.

**Fix minimo:** impostare seed Python/NumPy/PyTorch, salvare il seed nei metadati e,
se si usa CUDA, dichiarare che la perfetta determinismo GPU può non essere garantita.

#### P1.9 — Dati dichiarati locali ma assenti

Il README deve distinguere chiaramente:

- dati piccoli versionati;
- dati disponibili solo sul cluster;
- dati rigenerabili con download;
- artefatti non disponibili.

Non affermare “completi in locale” finché i file non sono realmente presenti nel
workspace di consegna.

#### P1.10 — Dipendenze mancanti

`requirements.txt` non include dipendenze usate direttamente:

- `cdsapi` per i downloader Capitanata;
- `ipywidgets` per lo slider del notebook;
- un runtime Jupyter, se il README promette l'esecuzione del notebook dopo il solo
  `pip install -r requirements.txt`.

**Fix minimo:** aggiungere le dipendenze dirette realmente necessarie oppure separare
chiaramente dipendenze core e notebook. Non aggiungere framework non usati.

#### P1.11 — Mappa web non riproducibile

`map_visualization.html` importa `data/capitanata_map_data.js`, ignorato da Git e mai
generato da codice versionato.

**DECISIONE UMANA:**

1. riparare in modo minimale aggiungendo un generatore deterministico e un piccolo
   artefatto demo; oppure
2. rimuovere la mappa web dal percorso principale della consegna e mantenere la
   mappa statica del notebook.

La seconda opzione è più aderente al principio “non strafare”.

#### P1.12 — “Operativo” è usato in senso troppo forte

Non esistono ingestione giornaliera, pipeline salvata completa, inferenza, output
della mappa o monitoraggio. Usare “modello selezionato” o “configurazione candidata
all'uso operativo”. Non implementare un servizio real-time per risolvere un problema
terminologico della relazione.

### P2 — Pulizia e manutenzione

#### P2.1 — Pipeline legacy `early_warning_train.py`

Problemi noti:

- cerca un file `era5_daily_weather_*` e variabili `temperature`/`precipitation` che
  non corrispondono alla pipeline Capitanata;
- passa silenziosamente a dati sintetici se il file manca;
- `lats` e `lons` sono definiti solo nel ramo sintetico ma salvati anche nel ramo reale;
- salva `tmax`, `tmin` e `tmean` tutti uguali a `temperature`;
- salva il modello calibrato senza lo scaler necessario;
- `early_warning_analyze.py` assume `LEAD=3` anche se il training accetta altri lead.

**DECISIONE UMANA:** marcarla come legacy e non usarla nella consegna è il percorso
minimo. Ripararla completamente ha senso solo se il gruppo vuole mantenerla.

#### P2.2 — Cache modelli incompleta e inutilizzata

`get_cached_model()` e `save_model_cache()` in V1 non vengono chiamate. Il ramo
PyTorch salverebbe uno `state_dict` senza ricostruire l'architettura in caricamento.

**Fix minimo:** non pubblicizzare la cache. Rimuoverla o completarla solo dopo
decisione umana; non è necessaria alla consegna.

#### P2.3 — Riferimenti e documenti stale

- `early_warning.ipynb` cita `forecasting_meteorologico.ipynb`, assente.
- Una cella markdown dice train 2018–2021, mentre il codice usa train 2018–2020 e
  validation 2021.
- `code/heatwave/download_gargano.py` è una versione vecchia 2015–2025 affiancata al
  downloader 1950–2024.
- `CLUSTER.md` dice che il prossimo passo è portare i risultati nel README, ma il
  README è già stato aggiornato parzialmente.
- `tmp/OVERVIEW.md` è non tracciato e descrive ancora principalmente il Po.

#### P2.4 — Assenza di test, citazioni dati e licenza

Servono test minimi per label e split. È inoltre opportuno aggiungere nel README:

- identificativi dei dataset CDS;
- periodo, area, variabili, unità e trasformazioni;
- riferimento Perkins & Alexander con DOI;
- fonte ufficiale AI4WATER/CID.

Una licenza del codice è utile, ma deve essere scelta dai proprietari e non da un
agente autonomamente.

## 5. Decisioni umane da raccogliere prima della fase implementativa

Creare una sezione “Decisioni approvate” in fondo a questo file o un issue/verbale
equivalente. Non dedurre le risposte dal codice esistente.

### D1 — Definizione ufficiale del target

- [ ] **Raccomandata:** CTX90pct standard, finestra totale 15 giorni (±7), almeno 3
      giorni consecutivi, tutti i giorni dell'evento marcati.
- [ ] Variante attuale ±15/31 giorni, rinominata e documentata.
- [ ] Altra definizione specificata dagli umani.

### D2 — Stagione di valutazione

- [ ] **Raccomandata minima:** target tutto-anno, metriche tutto-anno + JJA separate.
- [ ] Solo stagione calda/agricola, con mesi esplicitamente approvati.

### D3 — Dominio geografico

- [ ] Poligono ufficiale CID.
- [ ] Bounding box proxy approvato.
- [ ] Box ampio attuale, rinominando correttamente il caso di studio.

### D4 — Modelli della consegna

- [ ] **Raccomandata:** LogReg + Decision Tree + Random Forest + SVM; LSTM semplice
      come confronto opzionale coerente con la consegna.
- [ ] Includere anche CNN V1.
- [ ] Includere anche ResNet/BiLSTM V2.

Senza approvazione, non investire tempo in CNN, ResNet, BiLSTM o attention.

### D5 — Feature ufficiali

- [ ] Approvato il feature set bloccato in §2.3.
- [ ] Rimuovere anche Z500 per una versione più minimale.
- [ ] Approvate esplicitamente ulteriori feature: elencarle una per una.

### D6 — Mappa web

- [ ] **Raccomandata minima:** non fa parte della consegna ufficiale; mantenere solo
      visualizzazioni statiche/notebook.
- [ ] Riparare la mappa con un generatore dati minimo.

### D7 — Artefatto principale della consegna

- [ ] **Raccomandata minima:** README + RESULTS + script riproducibili; notebook Po
      chiaramente marcato come demo/appendice.
- [ ] Adattare il notebook principale alla Capitanata.
- [ ] Creare un nuovo notebook-report Capitanata leggero che carica risultati già
      calcolati, senza riaddestrare 75 anni interattivamente.

## 6. Protocollo sperimentale raccomandato

Questa sezione diventa vincolante solo dopo l'approvazione delle decisioni D1–D5.

### 6.1 Dati e split

- Dati: ERA5-Land `tmax`, `tmin`, `tmean` + indice regionale ERA5 Z500 già presente.
- Periodo: 1950–2024.
- Train: 1950–2010.
- Validation: 2011–2017.
- Test: 2018–2024.
- Finestra input: 7 giorni.
- Lead ufficiale: +3 giorni.
- Nessuno shuffle tra periodi.
- Soglia climatica, scaler, climatologie e feature derivate fit solo sul train.
- Hyperparameter/model selection e soglie operative solo sulla validation.
- Test utilizzato una sola volta per le metriche finali.

### 6.2 Modelli minimi

Per rispettare la consegna senza strafare:

1. Logistic Regression;
2. Decision Tree;
3. Random Forest;
4. SVM RBF;
5. LSTM semplice, solo se approvata come confronto opzionale.

Non serve che il modello più complesso vinca. Un risultato finale in cui LogReg è
migliore è perfettamente valido e più facile da motivare.

### 6.3 Tuning minimo

Se si decide di mantenere il tuning, usare griglie piccole già sperimentate:

- LogReg: `C ∈ {0.3, 1.0, 3.0}`;
- Decision Tree: profondità e `min_samples_leaf` in una griglia piccola approvata;
- Random Forest: `max_depth ∈ {10, None}`, `min_samples_leaf ∈ {1, 20}`;
- SVM: `C ∈ {1, 10}`.

Non avviare Optuna, Bayesian optimization o ricerche estese: non sono necessarie
alla consegna e aumenterebbero il rischio di overfitting sulla validation.

### 6.4 Soglie e calibrazione

Per ogni modello:

- riportare PR-AUC test, indipendente dalla soglia;
- riportare F1@0.5 solo come riferimento;
- scegliere l'eventuale soglia operativa sulla validation;
- applicare la soglia congelata al test.

Calibrare solo il modello candidato operativo, usando esclusivamente il train per il
fit/calibrazione interna. Validation resta per selezione e soglia. Il test non deve
partecipare.

### 6.5 Baseline e metriche

Minimo obbligatorio:

- prevalenza/no-skill;
- majority baseline;
- persistenza a +3 giorni;
- climatologia calcolata sul train;
- precision, recall e F1;
- PR-AUC come metrica principale;
- ROC-AUC come secondaria;
- Brier score e BSS per il modello calibrato;
- metriche JJA separate se D2 mantiene il target tutto-anno.

Il bootstrap a blocchi per anno può restare perché è già implementato, ma non
aggiungere metodi di incertezza più complessi. Con soli sette anni di test bisogna
dichiarare che i CI hanno pochi blocchi, anche se il train copre 75 anni.

### 6.6 Terminologia obbligatoria

- “campioni giorno-cella”, non “eventi” o “canicole” quando si descrive il recall;
- “associazione fisicamente motivata di Z500”, non “prova causale”;
- “geopotenziale/altezza geopotenziale a 500 hPa”, non “pressione Z500”;
- “modello candidato operativo”, non “sistema operativo” o “servizio operativo”.

## 7. Piano implementativo per fasi

### Fase 0 — Congelare le decisioni

**Azioni**

1. Far compilare agli umani D1–D7.
2. Registrare data, decisori e motivazione.
3. Non modificare label, dominio, feature o modelli prima dell'approvazione.

**Output**

- Decision record completato.
- Protocollo ufficiale scritto in massimo una pagina.

**Gate di uscita**

Tutte le decisioni che influenzano risultati ufficiali sono esplicite.

### Fase 1 — Rendere visibile la consegna e chiarire il perimetro

**File interessati**

- `README.md`;
- `Proposte_Progetti_ML_DM.pdf` eventualmente ripristinato dalla storia Git;
- `RESULTS.md`;
- `REVIEW.md`.

**Azioni**

1. Ripristinare o collegare il PDF della consegna, se il gruppo approva il file
   binario nel branch.
2. Scrivere nel README che il progetto ricade nella Proposta 6.
3. Rimuovere “con i modelli della Proposta 3”: la Proposta 3 riguarda crop type
   classification, non un pacchetto generico di algoritmi.
4. Distinguere chiaramente:
   - demo Po;
   - valutazione Capitanata;
   - benchmark opzionali V1/V2.
5. Non cambiare ancora numeri: marcarli come “da rigenerare” se dipendono da D1/D3.

**Criterio di accettazione**

Un lettore capisce in meno di due minuti qual è la consegna, qual è il caso finale e
quali risultati sono legacy.

### Fase 2 — Correggere e testare le label

**File interessati**

- `code/heatwave/labels.py`;
- `honest_eval.py`;
- `train_capitanata_models.py`;
- eventualmente `train_capitanata_models_v2.py` se approvato;
- `early_warning.ipynb` solo dopo aver stabilizzato le funzioni;
- nuova cartella minima `tests/`.

**Azioni**

1. Implementare D1 in un solo modulo condiviso.
2. Aggiungere una funzione esplicita per la soglia piatta, ma riutilizzare
   `heatwave_mask()` per le run.
3. Eliminare le formule duplicate `hot[2:] & ...` dai percorsi ufficiali.
4. Aggiungere test con `unittest`, evitando una nuova dipendenza se non necessaria:
   - run di 2/3/5 giorni;
   - bordo temporale;
   - nessun leakage della soglia dal test;
   - dimensioni e coordinate preservate;
   - finestra climatologica conforme a D1.
5. Mantenere un eventuale percorso `flat_legacy` solo se serve a riprodurre lo storico.

**Comando di verifica**

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python code/heatwave/labels.py
```

**Gate di uscita**

Test verdi e nessuna implementazione alternativa delle run nei file ufficiali.

### Fase 3 — Applicare il dominio geografico approvato

**File interessati**

- `code/heatwave/merge_capitanata.py` o la fase di caricamento dati;
- `honest_eval.py`;
- script benchmark;
- documentazione e figura del dominio.

**Azioni**

1. Implementare D3 senza aggiungere nuove variabili predittive.
2. Salvare coordinate/cell ID dopo la maschera: non perdere la relazione spaziale.
3. Registrare nel log numero di celle prima/dopo e area approssimata.
4. Verificare che train/val/test usino esattamente le stesse celle.
5. Aggiungere un controllo che fallisca se la maschera produce zero celle o una
   copertura palesemente diversa da quella approvata.

**Gate di uscita**

Il dominio dichiarato nel README coincide con quello effettivamente usato dal
codice.

### Fase 4 — Sistemare dati, dipendenze e bootstrap da clone

**File interessati**

- `requirements.txt`;
- `.gitignore`;
- `README.md`;
- eventuale `data/README.md`;
- downloader esistenti.

**Azioni**

1. Elencare tutte le dipendenze dirette necessarie ai percorsi ufficiali.
2. Aggiungere `cdsapi` se i downloader Capitanata restano supportati.
3. Aggiungere `ipywidgets` e runtime Jupyter solo se il notebook fa parte del
   percorso ufficiale.
4. Fare creare a `download_temps_openmeteo.py` anche `args.chunk_dir` quando manca.
5. Documentare dove si trova il file Capitanata sul cluster e come copiarlo.
6. Aggiungere checksum o almeno dimensione, variabili, date e conteggio celle atteso
   per validare il NetCDF dopo il trasferimento.
7. Non versionare centinaia di MB di dati nel repository senza decisione umana.

**Smoke test da clone**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_capitanata_models.py --help
python honest_eval.py --help
python code/heatwave/download_capitanata.py --help  # solo se viene aggiunta una CLI --help
```

**Gate di uscita**

I comandi documentati non falliscono per import mancanti e il README non promette
dati assenti.

### Fase 5 — Unificare split e costruzione delle finestre

**File interessati**

- `train_capitanata_models.py` come script ufficiale;
- `honest_eval.py`;
- V2 solo se approvato.

**Azioni**

1. Rendere i default 2010/2017 coerenti.
2. Costruire e restituire train, validation e test separati.
3. Conservare `time_idx`, `cell_idx` e coordinate per ogni campione.
4. Aggiungere assert:
   - target train non oltre 2010;
   - target validation tra 2011 e 2017;
   - target test dal 2018;
   - nessuna riga condivisa;
   - scaler fit solo su train.
5. Verificare il significato del lead: con look-back 7 e lead 3, l'ultimo input e il
   target devono essere separati da tre giorni secondo la convenzione dichiarata.
6. Correggere nel notebook la frase generica “lead ≥2 evita sovrapposizione”: con la
   vecchia label retrospettiva piatta non era sempre vero. Documentare la convenzione
   esatta anziché una regola generica.

**Gate di uscita**

Un test sintetico stampa date target attese per la prima e ultima riga di ogni split.

### Fase 6 — Rifare il benchmark minimo senza leakage

**File principale**

- `train_capitanata_models.py`.

**Azioni**

1. Rendere questo l'unico benchmark ufficiale.
2. Implementare solo i modelli approvati in D4.
3. Usare il feature set approvato D5.
4. Impostare seed NumPy e PyTorch.
5. Creare una selezione deterministica dei campioni di train; usare gli stessi ID
   per i modelli quando possibile.
6. Dichiarare esplicitamente il subset SVM se più piccolo.
7. Fare model/hyperparameter selection su validation.
8. Selezionare le soglie su validation.
9. Calcolare test metrics senza più toccare soglie o parametri.
10. Non proclamare un vincitore sulla sola F1@0.5; usare PR-AUC e il confronto con
    baseline.

**V2**

Se D4 non approva V2:

- non cancellare automaticamente lo script;
- aggiungere un avviso “esperimento non ufficiale / risultati non validati”;
- rimuovere la tabella V2 dalla sezione dei risultati finali.

Se D4 approva V2:

- correggere prima il leakage;
- allineare docstring e implementazione senza aggiungere feature non approvate;
- usare lo stesso protocollo e gli stessi split di V1.

**Gate di uscita**

Una ricerca testuale e una code review confermano che `y_test` compare soltanto nel
calcolo finale delle metriche.

### Fase 7 — Baseline e valutazione onesta

**File principale**

- `honest_eval.py`, eventualmente richiamato dal benchmark ufficiale.

**Azioni**

1. Allineare le label corrette.
2. Evitare la selezione del “miglior modello” usando PR-AUC del test nell'ablation.
   Il modello dell'ablation deve essere fissato prima, preferibilmente LogReg.
3. Calcolare baseline, BSS, JJA e CI con lo stesso test ufficiale.
4. Correggere le etichette dei grafici hard-coded `LogReg+z500` quando Z500 non è
   presente.
5. Specificare che il bootstrap ha sette blocchi annuali di test, non 75.
6. Se non viene approvata la metrica per evento, limitarsi a correggere il linguaggio.

**Gate di uscita**

`honest_eval.py` e benchmark restituiscono gli stessi valori per il modello/config
comune a parità di input.

### Fase 8 — Eseguire i run ufficiali

Non avviare questa fase finché P0.1–P0.5 non sono risolti e il dataset Capitanata non
è disponibile.

**Ordine dei run**

1. Smoke test su pochi anni/celle.
2. Run LogReg completo per validare pipeline e memoria.
3. Run dei modelli classici approvati.
4. LSTM semplice solo se approvata.
5. Bootstrap 1000 repliche solo sul modello finale, non su ogni esperimento.

**Metadati obbligatori**

```json
{
  "git_commit": "...",
  "command": "...",
  "data_file": "...",
  "data_size": "...",
  "train_end": 2010,
  "val_end": 2017,
  "test_start": 2018,
  "test_end": 2024,
  "label": "...",
  "label_window": "...",
  "domain": "...",
  "n_cells": 0,
  "features": [],
  "models": [],
  "seed": 42,
  "versions": {}
}
```

**Artefatti minimi**

- log completo;
- `run_metadata.json`;
- `metrics.csv`;
- confusion matrix e curve solo per i modelli presentati;
- reliability diagram del modello calibrato;
- nessun modello binario nel Git se troppo grande.

### Fase 9 — Aggiornare notebook e documentazione

Eseguire solo dopo aver congelato i risultati.

**README**

Deve contenere:

1. consegna e caso d'uso;
2. dominio geografico corretto;
3. definizione esatta del target;
4. dati e provenance;
5. split;
6. modelli realmente ufficiali;
7. tabella finale unica;
8. baseline e limiti;
9. comandi riproducibili;
10. cosa è disponibile localmente e cosa è sul cluster.

**RESULTS.md**

- Una sola tabella ufficiale.
- Tabelle V1/V2 precedenti marcate obsolete o rimosse dal percorso principale.
- Numeri generati dai file metriche, non trascritti manualmente.
- Niente emoji/corone necessarie: il tono deve essere tecnico.

**REVIEW.md**

- Separare chiaramente evidenze Po e Capitanata.
- Conservare i limiti utili: baseline, JJA, autocorrelazione, shift.
- Aggiornare le conclusioni solo con i run corretti.

**Notebook**

Seguire D7. In ogni caso:

- rimuovere riferimenti a file assenti;
- correggere train/val/test nel markdown;
- eliminare warning con path personali dagli output, rieseguendo o pulendo le celle;
- evitare fallback sintetico silenzioso per una consegna basata su dati reali;
- dichiarare in modo evidente quando un dataset è demo Po e non Capitanata.

### Fase 10 — Visualizzazioni

**Percorso raccomandato senza approvazione extra**

- mantenere mappe statiche generate da notebook/script;
- togliere dal README l'affermazione che la mappa HTML è immediatamente usabile;
- non costruire una web app.

**Solo se D6 approva la mappa web**

1. Aggiungere uno script, per esempio `generate_capitanata_map_data.py`.
2. Generare dati da dataset e risultati ufficiali, senza valori sintetici non marcati.
3. Salvare un estratto demo piccolo oppure documentare il comando di generazione.
4. Verificare unità Z500: geopotenziale `m²/s²` contro altezza geopotenziale `gpm`.
5. Documentare eventuale downsampling della griglia europea; 1.364 punti non
   corrispondono al box pieno a 0.25°.
6. Testare l'apertura della pagina da un server locale semplice.

### Fase 11 — Pulizia finale e controllo consegna

**Azioni**

1. Marcare i file legacy; non cancellarli senza approvazione.
2. Aggiornare `CLUSTER.md` allo stato reale.
3. Decidere con gli umani se versionare il PDF della consegna.
4. Aggiungere riferimenti scientifici e dataset.
5. Chiedere ai proprietari se vogliono una licenza.
6. Eseguire tutti i controlli finali.

**Comandi finali**

```bash
git status --short --branch
git diff --check
.venv/bin/python -m compileall -q . \
  -x '(^|/)(\.git|\.venv|docs|tmp)(/|$)'
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python code/heatwave/labels.py
.venv/bin/python honest_eval.py --help
.venv/bin/python train_capitanata_models.py --help
```

Se il notebook fa parte della consegna:

```bash
jupyter nbconvert --execute --to notebook early_warning.ipynb \
  --output /tmp/early_warning_verified.ipynb
```

Non sovrascrivere il notebook ufficiale durante il primo test di esecuzione.

## 8. Definition of Done

La consegna è pronta solo quando tutte le condizioni seguenti sono vere.

### Consegna e narrazione

- [ ] Il README identifica correttamente la Proposta 6.
- [ ] Po e Capitanata non sono mescolati.
- [ ] Esiste una sola configurazione sperimentale ufficiale.
- [ ] Tutte le affermazioni numeriche derivano dagli artefatti del run ufficiale.
- [ ] Limiti e risultati negativi sono dichiarati senza marketing eccessivo.

### Target e dati

- [ ] La definizione del target è approvata e testata.
- [ ] PA e flat hanno la stessa semantica di evento o sono chiaramente distinti come
      legacy.
- [ ] Il dominio geografico è approvato e documentato.
- [ ] La provenienza dei dati e le unità sono documentate.
- [ ] Il file dati usato è identificabile e validato.

### Validazione

- [ ] Train 1950–2010, validation 2011–2017, test 2018–2024 sono verificati dal log.
- [ ] Nessuna scelta usa il test.
- [ ] Baseline persistenza e climatologia sono presenti.
- [ ] PR-AUC e BSS sono riportati correttamente.
- [ ] Il recall è descritto come giorno-cella, salvo metrica eventi formalizzata.
- [ ] Seed e subset di training sono registrati.

### Riproducibilità

- [ ] `requirements.txt` copre i percorsi documentati.
- [ ] Test e compilazione passano.
- [ ] Il run ufficiale ha metadati e comando completo.
- [ ] I grafici sono generati dai risultati, non da numeri hard-coded.
- [ ] La mappa è funzionante oppure esplicitamente esclusa dalla consegna.
- [ ] Il README distingue file versionati, file sul cluster e file da generare.

### Scope

- [ ] Nessuna feature non approvata è entrata nel modello ufficiale.
- [ ] Nessun modello non approvato è presentato come risultato finale.
- [ ] Non sono stati aggiunti deploy, servizi o infrastruttura non richiesti.

## 9. Sequenza rapida per il prossimo agente

Chi riprende il lavoro deve fare, nell'ordine:

1. leggere integralmente questo file;
2. controllare `git status` e non toccare modifiche altrui;
3. leggere le decisioni D1–D7;
4. se una decisione manca, fermarsi e chiederla agli umani;
5. correggere prima label e test, senza lanciare run costosi;
6. correggere dominio e split;
7. rendere il benchmark privo di leakage;
8. eseguire smoke test;
9. ottenere conferma prima del run cluster completo;
10. aggiornare i documenti soltanto dopo aver ricevuto i nuovi artefatti.

Non iniziare dalle reti neurali, dalla mappa o dalla grafica. Finché target, dominio e
split non sono congelati, qualunque miglioramento di modello produce numeri destinati
a essere scartati.

## 10. Decisioni approvate e registro avanzamento

Compilare questa sezione durante l'esecuzione.

### Decisioni

| ID | Decisione | Scelta approvata | Data | Approvata da |
|---|---|---|---|---|
| D1 | Target | Da decidere | — | — |
| D2 | Stagione | Da decidere | — | — |
| D3 | Dominio | Da decidere | — | — |
| D4 | Modelli | Da decidere | — | — |
| D5 | Feature | Da decidere | — | — |
| D6 | Mappa | Da decidere | — | — |
| D7 | Artefatto principale | Da decidere | — | — |

### Avanzamento

| Fase | Stato | Commit/artefatto | Note |
|---|---|---|---|
| 0 — Decisioni | Non iniziata | — | — |
| 1 — Consegna e perimetro | Non iniziata | — | — |
| 2 — Label e test | Non iniziata | — | — |
| 3 — Dominio | Non iniziata | — | — |
| 4 — Dati e dipendenze | Non iniziata | — | — |
| 5 — Split e finestre | Non iniziata | — | — |
| 6 — Benchmark | Non iniziata | — | — |
| 7 — Valutazione onesta | Non iniziata | — | — |
| 8 — Run ufficiali | Non iniziata | — | — |
| 9 — Documentazione | Non iniziata | — | — |
| 10 — Visualizzazioni | Non iniziata / opzionale | — | — |
| 11 — QA finale | Non iniziata | — | — |

## 11. Riferimenti da usare nella relazione

- Consegna del corso: `Proposte_Progetti_ML_DM.pdf`, presente nel branch `main` e
  rimosso dal branch corrente nel commit di pulizia `6b0d0d9`.
- Perkins, S. E. & Alexander, L. V. (2013), *On the Measurement of Heat Waves*,
  Journal of Climate 26(13), DOI
  [`10.1175/JCLI-D-12-00383.1`](https://doi.org/10.1175/JCLI-D-12-00383.1).
- Pagina ufficiale del caso di studio:
  [The Capitanata Coastal Irrigation District — AI4WATER](https://ai4water.unibs.it/the-capitanata-coastal-irrigation-district-cid/).
- Dataset temperatura: Copernicus CDS,
  `derived-era5-land-daily-statistics`.
- Dataset geopotenziale: Copernicus CDS,
  `derived-era5-pressure-levels-daily-statistics`, livello 500 hPa.

Quando si aggiornano README e report, citare le fonti primarie e riportare gli
identificativi esatti dei dataset. Evitare riferimenti generici a “ERA5” quando il
codice usa una collection derivata specifica.
