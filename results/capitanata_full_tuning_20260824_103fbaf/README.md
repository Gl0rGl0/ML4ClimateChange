# Full tuning omogeneo Capitanata del 24 agosto 2026

## Stato, risultato e ruolo di questo snapshot

Questo snapshot e' la fonte canonica del confronto omogeneo finale fra i sei
modelli scalabili sulla Capitanata. Il job SLURM `1953` e' terminato correttamente
con `status: completed`, exit status `0` e nessuno swap. Tutte le 19
configurazioni dichiarate prima del submit sono state addestrate sugli
11.425.023 esempi del train completo; tuning, early stopping, scelta della soglia
e scelta del vincitore hanno usato soltanto la validation.

Il vincitore ufficiale e' la **1D-CNN**, con PR-AUC di validation `0,34013`.
Questo e' il risultato da dichiarare quando si descrive il protocollo di
selezione. Sul test finale, tuttavia, la **Logistic Regression** ottiene PR-AUC,
F1 e ROC-AUC superiori alla CNN. Il risultato di test non autorizza a cambiare
retroattivamente il vincitore: e' invece evidenza di instabilita' fra periodi e
va discusso apertamente.

La conclusione corretta e' quindi:

- la CNN e' il modello selezionato in modo predefinito sulla validation;
- la Logistic Regression generalizza meglio nel periodo di test secondo le
  principali metriche di ranking e classificazione;
- la CNN supera le baseline di persistenza e climatologia in PR-AUC, ma non
  supera la persistenza in F1 alla soglia scelta;
- nessuno dei sei modelli produce probabilita' ben calibrate: tutti hanno Brier
  Skill Score negativo sul test;
- il full tuning e' concluso e non serve un'altra run per completare il
  confronto richiesto. Eventuali esperimenti ulteriori devono essere proposti
  separatamente e approvati dagli umani.

Il precedente snapshot
[`capitanata_homogeneous_20260823_eebc9d9`](../capitanata_homogeneous_20260823_eebc9d9/)
resta il pilot riproducibile del protocollo reduced-to-full. Non deve essere
confuso con questo risultato finale.

## Identita' verificabile dell'esecuzione

| Campo | Valore |
|---|---|
| Directory del run sul cluster | `/home/dlstudenti/mldm/cesari/ml4climate/runs/capitanata_full_tuning_20260824_103fbaf` |
| Directory output sul cluster | `results/full_tuning_frozen_grid` |
| Job SLURM | `1953` |
| Host | `corso-informatica-t4` |
| Commit del benchmark | `103fbaff849336420321ab306b3ce39adc79dcaa` |
| Commit della preparazione dati | `eebc9d956a2301ec6453ad77849b0087d7f7e71a` |
| SHA-256 del NetCDF sorgente | `61b641da4b43e2b389cd506a9104ce7e8916d060e1cdd51cdc1619ca32e3aeeb` |
| SHA-256 del protocollo preparato | `acc31465b8608ac3901ec421a09cf52e49353c9d2090534432fe41c3ac0e9b73` |
| SHA-256 della griglia di tuning materializzata | `5598aa9f4880d6c70212615dcc2073278f080b844fbd8c27ee56b2270afb1a28` |
| Seed | `42` |
| Ambiente | Python `3.10.12`, NumPy `2.2.6`, scikit-learn `1.7.2`, PyTorch `2.13.0+cpu` |
| Risorse richieste | 40 CPU, 64 GB RAM, partizione `batch` |
| Inizio wrapper | `2026-08-24 00:39:57 CEST` |
| Fine wrapper | `2026-08-24 07:49:41 CEST` |
| Durata wall-clock | `7h 09m 41s` (`25.777,14 s` nei metadati Python) |
| Memoria residente massima | `34.811.996 KiB`, circa `34,8 GB` o `33,2 GiB` |
| CPU media osservata | `1915%`, circa 19,15 core medi |
| Swap | `0` |
| Exit status | `0` |

Il codice e' stato copiato nella directory isolata del run al commit `103fbaf`.
La sottodirectory `prepared/` e' un link ai dati preparati dal job `1947` del
pilot. Il riuso e' intenzionale: garantisce che pilot e full tuning usino le
stesse identiche matrici di train, validation e test. Il relativo hash e'
registrato sia nei metadati sia in questo snapshot.

## Domanda sperimentale

L'esperimento risponde a questa domanda delimitata:

> Fra Logistic Regression, Decision Tree, Random Forest, LSTM, 1D-CNN e BiLSTM
> con Attention, quale configurazione ottiene la migliore PR-AUC sulla
> validation 2011-2017 quando viene addestrata sul train completo 1950-2010, e
> come si comportano le configurazioni cosi' selezionate sul test 2018-2024?

Non risponde invece a domande su nuovi territori, su nuove feature, su modelli
non approvati o su un'ottimizzazione esaustiva. La SVM RBF e' intenzionalmente
assente dal full per il costo non scalabile osservato nel benchmark reduced da
50.000 righe. ResNet e ulteriori architetture non appartengono al protocollo
approvato.

## Dati e unita' di osservazione

Il file sorgente e' `era5land_capitanata_1950_2024.nc`, di `99.937.095` byte. Il
caso di studio usa il box geografico `[40,0; 43,0] N x [14,0; 17,5] E`: non si
tratta di un singolo paese chiamato “Capitanata”, ma dell'area della Capitanata
e del Gargano centrata sulla piana di Foggia e sul relativo distretto irriguo.

Il dataset contiene temperature giornaliere ERA5-Land e l'indice regionale di
geopotenziale a 500 hPa derivato da ERA5. Delle celle della griglia nel box, 513
sono terrestri e hanno dati completi. Ogni esempio del benchmark e' una
**cella-giorno**: le metriche non sono calcolate su eventi indipendenti e non
sono metriche aggregate per singola ondata di calore.

Le stesse 513 celle compaiono in train, validation e test. Lo split misura
quindi generalizzazione **temporale**, non generalizzazione spaziale verso aree
mai viste.

### Target

Il target versionato e' una variante `CTX90pct`:

1. per ogni cella e giorno dell'anno si calcola il 90° percentile di `Tmax`;
2. il percentile usa esclusivamente gli anni di train e una finestra circolare
   di 31 giorni, cioe' il giorno centrale piu' o meno 15 giorni;
3. un giorno e' caldo quando `Tmax` supera strettamente quella soglia;
4. sono positivi tutti i giorni appartenenti a una sequenza di almeno tre
   giorni caldi consecutivi, incluso l'inizio retro-marcato della sequenza.

Questa implementazione e' ispirata alla definizione Perkins & Alexander, ma non
deve essere presentata come una riproduzione letterale e completa dello standard
pubblicato. La formulazione corretta e' “variante CTX90pct con climatologia
train-only a finestra di 31 giorni e almeno tre giorni consecutivi”.

### Orizzonte e forma dell'input

Per prevedere il target al giorno `t`, il modello riceve sette giorni, da `t-9`
a `t-3`. L'ultima osservazione e' quindi tre giorni prima del target: il lead
operativo e' `+3` giorni. Il valore interno `horizon_index_offset=9` non significa
un lead di nove giorni; include sei intervalli fra i sette giorni di look-back
piu' i tre giorni di anticipo.

Ogni sequenza `7 x 10` viene conservata in ordine `(look_back, feature)` e
appiattita in 70 colonne per le matrici comuni. I modelli deep la ricostruiscono
come sequenza; i modelli scikit-learn usano direttamente le 70 colonne.

| Feature giornaliera | Significato |
|---|---|
| `tmax` | temperatura massima |
| `tmin` | temperatura minima |
| `tmean` | temperatura media |
| `trange` | escursione `tmax - tmin` |
| `tmax_anom` | anomalia di Tmax rispetto alla media train-only del giorno dell'anno |
| `tmean_anom` | anomalia di Tmean rispetto alla media train-only del giorno dell'anno |
| `heat_margin` | distanza `tmax - soglia P90` |
| `z500_anom` | anomalia train-only dell'indice regionale Z500 |
| `sin_doy` | codifica ciclica seno del giorno dell'anno |
| `cos_doy` | codifica ciclica coseno del giorno dell'anno |

### Split temporali

| Split | Periodo target | Giorni target | Righe cella-giorno | Positivi | Prevalenza |
|---|---|---:|---:|---:|---:|
| Train | 1950-01-10 – 2010-12-31 | 22.271 | 11.425.023 | 540.725 | 0,04733 |
| Validation | 2011-01-01 – 2017-12-31 | 2.557 | 1.311.741 | 140.681 | 0,10725 |
| Test | 2018-01-01 – 2024-12-31 | 2.557 | 1.311.741 | 194.369 | 0,14818 |

La prevalenza cresce molto fra train, validation e test. Questo e' un segnale di
shift temporale e rende accuracy e confronti a soglia fissa particolarmente poco
informativi. La PR-AUC, implementata tramite `average_precision_score`, e' stata
percio' scelta come obiettivo primario.

## Protocollo anti-leakage e selezione

La pipeline segue questi passaggi, nello stesso ordine per tutti i modelli:

1. target, climatologie, anomalie e baseline climatologica sono calcolati usando
   il train come periodo di riferimento;
2. `StandardScaler` e' fittato sulle 11.425.023 righe del solo train e applicato
   senza refit a validation e test;
3. ogni configurazione e' addestrata sul train completo;
4. la PR-AUC sulla validation sceglie una configurazione per modello;
5. per quella configurazione, la soglia che massimizza F1 e' scelta sulla sola
   validation;
6. la PR-AUC di validation sceglie il vincitore fra modelli;
7. soltanto a selezione terminata vengono registrate le metriche di test;
8. bootstrap e reliability sono calcolati sul test per il solo vincitore.

Logistic Regression, Decision Tree e Random Forest usano
`class_weight="balanced"`. I modelli deep usano
`BCEWithLogitsLoss(pos_weight=negativi/positivi)`, Adam, massimo 15 epoche ed
early stopping con `patience=3` sulla PR-AUC di validation. Il forte peso della
classe positiva aiuta il ranking e il recall, ma contribuisce a rendere gli
score non calibrati come probabilita'.

I modelli classici usano `random_state=42`. Per ogni famiglia deep la prima
configurazione usa seed 42 e la seconda seed 43. Non sono state eseguite repliche
multi-seed.

Il test del pilot era gia' stato osservato prima di questa run. Per limitare una
scelta guidata dal test, la griglia compatta e i criteri sono stati congelati nel
commit precedente al submit e non sono stati modificati durante la run. Il test
non e' stato usato dal codice per tuning, early stopping, soglia o vincitore; non
va tuttavia descritto come un test mai osservato in assoluto nella storia del
progetto.

## Griglia completa e tempi delle 19 configurazioni

Il tempo di ogni riga comprende fit e inferenza necessaria a calcolare la
PR-AUC di validation. Per i modelli deep comprende tutte le epoche eseguite e la
validation a ogni epoca.

| Modello | Config | Parametri | PR-AUC val | Epoca migliore | Tempo |
|---|---:|---|---:|---:|---:|
| Logistic Regression | 1 | `C=0,3` | 0,314186 | – | 10m01s |
| Logistic Regression | 2 | `C=1` | 0,314166 | – | 9m22s |
| **Logistic Regression** | **3** | **`C=3`** | **0,314246** | – | 10m26s |
| Decision Tree | 1 | `depth=5, leaf=1` | 0,271453 | – | 11m30s |
| Decision Tree | 2 | `depth=5, leaf=20` | 0,271453 | – | 11m41s |
| Decision Tree | 3 | `depth=10, leaf=1` | 0,287914 | – | 19m44s |
| **Decision Tree** | **4** | **`depth=10, leaf=20`** | **0,288418** | – | 20m08s |
| Decision Tree | 5 | `depth=None, leaf=1` | 0,124261 | – | 38m10s |
| Decision Tree | 6 | `depth=None, leaf=20` | 0,148911 | – | 37m09s |
| Random Forest | 1 | `100 alberi, depth=10, leaf=1` | 0,312563 | – | 6m12s |
| **Random Forest** | **2** | **`100 alberi, depth=10, leaf=20`** | **0,316860** | – | 6m14s |
| Random Forest | 3 | `100 alberi, depth=None, leaf=1` | 0,268130 | – | 10m19s |
| Random Forest | 4 | `100 alberi, depth=None, leaf=20` | 0,293000 | – | 9m55s |
| LSTM | 1 | `hidden=32, layers=1, dropout=0,1, lr=0,003` | 0,280350 | 1 | 21m54s |
| **LSTM** | **2** | **`hidden=64, layers=2, dropout=0,2, lr=0,001`** | **0,291176** | **5** | 1h01m04s |
| 1D-CNN | 1 | `hidden=32, dropout=0,2, lr=0,003` | 0,329425 | 1 | 13m36s |
| **1D-CNN** | **2** | **`hidden=64, dropout=0,2, lr=0,001`** | **0,340125** | **4** | 24m11s |
| **BiLSTM + Attention** | **1** | **`hidden=32, dropout=0,2, lr=0,003`** | **0,287046** | **1** | 33m04s |
| BiLSTM + Attention | 2 | `hidden=64, dropout=0,2, lr=0,001` | 0,266342 | 1 | 53m12s |

Le configurazioni senza limite di profondita' di Decision Tree e Random Forest
sono peggiori delle versioni regolarizzate sulla validation. Nel Decision Tree
sono anche le piu' lente: aumentare la complessita' non ha prodotto un modello
migliore.

### Tempo aggregato per famiglia

| Famiglia | Configurazioni | Somma tempi configurazioni |
|---|---:|---:|
| Logistic Regression | 3 | 29m50s |
| Decision Tree | 6 | 2h18m23s |
| Random Forest | 4 | 32m39s |
| LSTM | 2 | 1h22m58s |
| 1D-CNN | 2 | 37m46s |
| BiLSTM + Attention | 2 | 1h26m16s |
| **Totale misurato nelle configurazioni** | **19** | **6h47m52s** |

La differenza di circa `21m45s` rispetto al wall-clock totale comprende scaler e
materializzazione delle cache scalate, inferenza finale sul test, scrittura degli
artefatti, reliability e 1.000 bootstrap. Non e' possibile attribuire quella
differenza con precisione a un singolo passaggio dal solo log aggregato.

## Configurazioni e soglie selezionate sulla validation

| Modello | Configurazione selezionata | PR-AUC val | Epoca | Soglia max-F1 val | F1 val |
|---|---|---:|---:|---:|---:|
| Logistic Regression | `C=3` | 0,314246 | – | 0,728810 | 0,404810 |
| Decision Tree | `depth=10, leaf=20` | 0,288418 | – | 0,764274 | 0,399383 |
| Random Forest | `100 alberi, depth=10, leaf=20` | 0,316860 | – | 0,669864 | 0,398841 |
| LSTM | `hidden=64, layers=2, dropout=0,2, lr=0,001` | 0,291176 | 5 | 0,251604 | 0,345706 |
| **1D-CNN** | **`hidden=64, dropout=0,2, lr=0,001`** | **0,340125** | **4** | **0,720843** | **0,390008** |
| BiLSTM + Attention | `hidden=32, dropout=0,2, lr=0,003` | 0,287046 | 1 | 0,687691 | 0,367845 |

La Random Forest e' seconda sulla PR-AUC di validation (`0,31686`) e la Logistic
Regression terza (`0,31425`). La differenza RF-LogReg e' piccola; non e' stato
calcolato un intervallo di confidenza appaiato fra i due modelli.

## Metriche di validation annuali

Le righe seguenti usano per F1, precision e recall la soglia massimizzante F1
scelta sulla stessa validation. ROC-AUC, PR-AUC, Brier e BSS sono indipendenti da
quella soglia.

| Modello | F1 | Precision | Recall | ROC-AUC | PR-AUC | Brier | BSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,40481 | 0,31304 | 0,57269 | 0,81334 | 0,31425 | 0,21989 | -1,21323 |
| Decision Tree | 0,39938 | 0,30382 | 0,58267 | 0,76924 | 0,28842 | 0,20442 | -1,05746 |
| Random Forest | 0,39884 | 0,30860 | 0,56369 | 0,80415 | 0,31686 | 0,18794 | -0,89164 |
| LSTM | 0,34571 | 0,25259 | 0,54756 | 0,77262 | 0,29118 | 0,13757 | -0,38466 |
| **1D-CNN** | **0,39001** | **0,29675** | **0,56875** | **0,79866** | **0,34013** | **0,18568** | **-0,86883** |
| BiLSTM + Attention | 0,36785 | 0,27819 | 0,54277 | 0,78366 | 0,28705 | 0,17767 | -0,78820 |

“Vincitore” non significa migliore su tutte le colonne: significa esclusivamente
massima PR-AUC di validation, come definito prima di eseguire il test.

## Metriche finali di test annuali

| Modello | Soglia val | F1 test | Precision | Recall | ROC-AUC | PR-AUC | Brier | BSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0,72881 | **0,45742** | **0,35713** | **0,63603** | **0,79886** | **0,39773** | 0,25544 | -0,88267 |
| Decision Tree | 0,76427 | 0,40600 | 0,32398 | 0,54364 | 0,73433 | 0,33562 | 0,24057 | -0,77310 |
| Random Forest | 0,66986 | 0,41970 | 0,33387 | 0,56494 | 0,78237 | 0,36481 | 0,21700 | -0,59942 |
| LSTM | 0,25160 | 0,37971 | 0,28345 | 0,57500 | 0,73601 | 0,33177 | **0,17627** | **-0,29922** |
| **1D-CNN, vincitore ufficiale** | **0,72084** | **0,41865** | **0,32052** | **0,60340** | **0,76982** | **0,37219** | **0,23039** | **-0,69809** |
| BiLSTM + Attention | 0,68769 | 0,38731 | 0,29460 | 0,56519 | 0,74756 | 0,32157 | 0,22677 | -0,67141 |

Sul test la Logistic Regression ha la migliore PR-AUC (`0,39773`), ROC-AUC
(`0,79886`) e F1 (`0,45742`). LSTM ha il Brier meno cattivo, ma il suo BSS resta
negativo. Queste osservazioni descrivono la generalizzazione; non costituiscono
un nuovo round di selezione.

### Effetto della soglia scelta sulla validation

| Modello | F1 test a soglia val | F1 test a soglia 0,5 | Differenza |
|---|---:|---:|---:|
| Logistic Regression | 0,45742 | 0,38727 | +0,07015 |
| Decision Tree | 0,40600 | 0,37655 | +0,02945 |
| Random Forest | 0,41970 | 0,40662 | +0,01308 |
| LSTM | 0,37971 | 0,37215 | +0,00756 |
| 1D-CNN | 0,41865 | 0,39779 | +0,02086 |
| BiLSTM + Attention | 0,38731 | 0,38750 | -0,00019 |

La soglia `0,5` non era un iperparametro da modificare arbitrariamente. La
pipeline ha scelto una soglia diversa per ogni modello sulla validation. In
cinque casi su sei questa scelta migliora F1 anche sul test; la differenza
trascurabile e negativa della BiLSTM mostra comunque che la soglia non si
trasferisce perfettamente tra periodi.

## Risultati estivi JJA sul test

Queste metriche sono calcolate soltanto su giugno, luglio e agosto (`330.372`
righe, prevalenza `0,24601`). Usano la stessa soglia annuale scelta sulla
validation: non e' stato effettuato tuning separato sull'estate.

| Modello | F1 | Precision | Recall | ROC-AUC | PR-AUC | Brier | BSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | **0,58668** | **0,47919** | 0,75632 | **0,81727** | **0,54452** | 0,26669 | -0,21429 |
| Decision Tree | 0,51153 | 0,43336 | 0,62412 | 0,73054 | 0,46654 | 0,26545 | -0,20864 |
| Random Forest | 0,51441 | 0,42602 | 0,64910 | 0,76650 | 0,48902 | 0,24057 | -0,09540 |
| LSTM | 0,50000 | 0,38692 | 0,70647 | 0,74411 | 0,47902 | **0,23052** | **-0,04963** |
| 1D-CNN | 0,53373 | 0,39323 | **0,83044** | 0,78813 | 0,53053 | 0,31250 | -0,42287 |
| BiLSTM + Attention | 0,50084 | 0,39270 | 0,69120 | 0,74215 | 0,44214 | 0,27833 | -0,26733 |

La CNN ha il recall estivo piu' alto, mentre Logistic Regression mantiene F1,
precision, ROC-AUC e PR-AUC migliori. Anche in JJA nessun modello ha BSS positivo.

## Baseline

Le baseline non vengono addestrate come i modelli:

- **persistence** usa come score lo stato heatwave osservato tre giorni prima;
- **climatology** usa la frequenza positiva per giorno dell'anno calcolata sul
  train e ripetuta su tutte le celle;
- **majority** assegna sempre score zero.

### Baseline annuali

| Split | Baseline | F1 | ROC-AUC | PR-AUC | Brier | BSS |
|---|---|---:|---:|---:|---:|---:|
| Validation | persistence | 0,41795 | 0,67402 | 0,23711 | 0,12485 | -0,25658 |
| Validation | climatology | 0,00000 | 0,52844 | 0,12020 | 0,09935 | 0,00000 |
| Validation | majority | 0,00000 | 0,50000 | 0,10725 | 0,10725 | -0,07945 |
| Test | persistence | **0,48703** | 0,69882 | **0,31326** | 0,15191 | -0,11963 |
| Test | climatology | 0,00000 | 0,55706 | 0,18408 | **0,13568** | 0,00000 |
| Test | majority | 0,00000 | 0,50000 | 0,14818 | 0,14818 | -0,09213 |

La CNN migliora la PR-AUC test rispetto a persistence (`0,37219` contro
`0,31326`) e climatology (`0,18408`), ma il suo F1 (`0,41865`) e' inferiore alla
persistenza (`0,48703`). PR-AUC valuta il ranking su tutte le soglie; F1 valuta
una singola regola decisionale. Le due affermazioni sono compatibili.

### Baseline JJA sul test

| Baseline | F1 | ROC-AUC | PR-AUC | Brier | BSS |
|---|---:|---:|---:|---:|---:|
| persistence | 0,58200 | 0,72242 | 0,44249 | 0,20434 | +0,06958 |
| climatology | 0,00000 | 0,52087 | 0,26576 | 0,21962 | 0,00000 |
| majority | 0,00000 | 0,50000 | 0,24601 | 0,24601 | -0,12016 |

In JJA persistence ha perfino BSS positivo e F1 superiore alla CNN. La Logistic
Regression la supera di poco in F1 (`0,58668` contro `0,58200`) e piu' chiaramente
in PR-AUC (`0,54452` contro `0,44249`). Non sono disponibili intervalli appaiati
della differenza.

## Bootstrap del vincitore e affidabilita' probabilistica

Sono state eseguite 1.000 repliche bootstrap sul test della sola CNN. Il
ricampionamento avviene per blocchi di anno: vengono estratti con rimpiazzo sette
anni e, per ogni anno scelto, si mantengono insieme tutti i suoi giorni e tutte
le 513 celle. Questo preserva meglio la dipendenza temporale rispetto a un
bootstrap per singola riga, ma non elimina la dipendenza spaziale interna a ogni
anno.

| Metrica CNN test | Stima puntuale | IC bootstrap 95% |
|---|---:|---:|
| PR-AUC | 0,37219 | [0,26946; 0,44715] |
| ROC-AUC | 0,76982 | [0,74492; 0,79327] |
| F1 | 0,41865 | [0,34171; 0,47719] |
| BSS | -0,69809 | [-1,27629; -0,40396] |

L'intero intervallo del BSS e' sotto zero: rispetto alla climatologia train-only,
gli score CNN sono inaffidabili come probabilita'. Il bootstrap riguarda la CNN
sola, non la differenza CNN-LogReg o CNN-persistence; non supporta quindi una
tesi di superiorita' statisticamente significativa fra modelli.

Il reliability diagram usa dieci bin a numerosita' uguale. I punti grezzi sono:

| Score medio previsto | Frequenza osservata |
|---:|---:|
| 0,00113 | 0,01330 |
| 0,01087 | 0,03771 |
| 0,03972 | 0,05137 |
| 0,10823 | 0,06228 |
| 0,24290 | 0,08527 |
| 0,44221 | 0,13090 |
| 0,62699 | 0,16593 |
| 0,75371 | 0,21214 |
| 0,85256 | 0,28240 |
| 0,93396 | 0,44046 |

Ai punteggi alti corrispondono frequenze reali molto piu' basse: la CNN e'
fortemente overconfident. La figura originale e' disponibile qui:

![Reliability diagram della 1D-CNN](full_tuning/winner_reliability.png)

## Confronto con il pilot reduced-to-full

Il pilot addestrava il full con una sola configurazione per modello, scelta prima
sul campione reduced da 50.000 righe. Il full tuning prova invece la griglia
direttamente sugli 11,4 milioni di righe. Le differenze sotto sono
`full tuning - pilot`.

| Modello | Delta PR-AUC val | Delta PR-AUC test | Delta F1 test | Delta ROC-AUC test | Delta BSS test |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | +0,00006 | -0,00008 | +0,00020 | +0,00003 | +0,00011 |
| Decision Tree | +0,01697 | +0,00145 | -0,04227 | -0,04447 | +0,10337 |
| Random Forest | +0,02386 | +0,04911 | +0,03851 | +0,04263 | -0,74850 |
| LSTM | +0,01083 | -0,01967 | -0,02600 | -0,02873 | +0,47419 |
| 1D-CNN | +0,01070 | -0,03463 | -0,02350 | -0,01526 | +0,18207 |
| BiLSTM + Attention | 0,00000 | 0,00000 | 0,00000 | 0,00000 | 0,00000 |

Il tuning completo migliora per costruzione o uguaglia la PR-AUC di validation di
tutti i modelli. Questo miglioramento non si trasferisce automaticamente al
test: CNN e LSTM peggiorano, Decision Tree cambia poco in PR-AUC ma peggiora in
F1/ROC-AUC, mentre Random Forest migliora nettamente il ranking ma perde la buona
calibrazione del pilot. La configurazione BiLSTM selezionata e' identica nei due
run e produce gli stessi numeri.

L'esperimento e' quindi utile: mostra empiricamente che gli iperparametri scelti
su 50.000 righe non sempre sono i migliori sul full e che una validation migliore
non garantisce un miglior periodo di test. Non autorizza pero' un terzo tuning
guidato dai numeri di test appena osservati.

Per le reti, il full tuning risolve parzialmente il problema osservato nel pilot:
LSTM e CNN selezionano rispettivamente epoca 5 ed epoca 4 invece della prima
epoca. La BiLSTM continua a scegliere epoca 1; la configurazione piu' grande e'
piu' lenta e peggiore.

## Interpretazione consigliata per l'orale

Una formulazione sintetica ma corretta e':

> Abbiamo costruito un early-warning cella-giorno a tre giorni per una variante
> CTX90pct sulla Capitanata, usando 75 anni di ERA5-Land e Z500. Abbiamo separato
> temporalmente train 1950-2010, validation 2011-2017 e test 2018-2024. Sul
> cluster abbiamo confrontato in modo omogeneo sei modelli, con 19
> configurazioni addestrate sul train completo. Iperparametri, early stopping,
> soglie e vincitore dipendono solo dalla validation. La CNN vince la selezione
> con PR-AUC validation 0,340; sul test la Logistic Regression e' invece la
> migliore con PR-AUC 0,398. La CNN batte la persistenza nel ranking ma non in F1
> e non e' calibrata, quindi il risultato e' promettente come classificatore ma
> non ancora come probabilita' operativa affidabile.

Domande prevedibili e risposta:

- **Perche' PR-AUC?** La classe positiva e' rara e la prevalenza cambia nel
  tempo; PR-AUC e' piu' informativa dell'accuracy e concentra l'attenzione sulla
  classe positiva.
- **Perche' la CNN e' vincitrice se LogReg va meglio sul test?** Il vincitore era
  definito a priori sulla validation. Scegliere LogReg dopo aver visto il test
  sarebbe test leakage. Si riporta pero' onestamente la migliore generalizzazione
  descrittiva di LogReg.
- **La soglia 0,5 e' stata usata?** E' riportata solo come riferimento. Ogni
  soglia operativa e' stata scelta massimizzando F1 sulla validation.
- **Perche' non SVM full?** Sul reduced era lenta e poco scalabile; il protocollo
  approvato la limita a 50.000 righe. Il confronto SVM-full non e' necessario per
  concludere il benchmark approvato.
- **La CNN da' una probabilita' di ondata?** Produce uno score utile al ranking,
  ma BSS e reliability mostrano che non va interpretato come probabilita'
  calibrata.
- **Il modello generalizza a un'altra regione?** Non e' stato testato: le celle
  sono le stesse in tutti gli split. E' stata valutata la generalizzazione a
  anni futuri.
- **Perche' il test e' piu' positivo del train?** Il target e' relativo alla
  climatologia storica train-only e il periodo recente e' piu' caldo; lo shift
  di prevalenza e' parte della difficolta' reale.

## Limiti che devono restare visibili

1. Il target e' una variante CTX90pct, non l'implementazione letterale completa
   di Perkins & Alexander.
2. Le righe cella-giorno sono temporalmente e spazialmente correlate; il numero
   di righe non equivale al numero di osservazioni indipendenti.
3. Il bootstrap blocca per anno ma non fornisce confronti appaiati fra modelli.
4. Lo split verifica anni futuri sulle stesse celle, non aree geografiche nuove.
5. Il test del pilot era gia' noto; la griglia congelata riduce, ma non annulla,
   i gradi di liberta' del ricercatore.
6. La ricerca comprende 19 configurazioni compatte e un seed per
   configurazione, non un'ottimizzazione esaustiva o una stima della varianza fra
   seed.
7. SVM non e' stata addestrata sul full e non va confrontata numericamente con i
   sei modelli full.
8. Tutti i BSS test annuali sono negativi; gli score non sono probabilita'
   operative calibrate.
9. La persistenza resta una baseline molto competitiva, soprattutto per F1 e in
   estate.
10. La selezione massimizza una metrica statistica, non una funzione di costo
    concordata con un gestore irriguo.

## Cosa e' concluso e cosa resta da fare

### Necessario per chiudere la consegna, senza nuovi esperimenti

- usare questo snapshot come unica fonte per le tabelle finali;
- aggiornare eventuali slide o testo dell'elaborato che riportano ancora i
  benchmark storici non omogenei o il pilot come risultato finale;
- dichiarare sempre split, target, unita' cella-giorno, criterio di selezione e
  baseline insieme ai risultati;
- includere la distinzione CNN selezionata / LogReg migliore sul test;
- includere almeno il limite di calibrazione e il confronto con persistence;
- conservare sul cluster gli artefatti pesanti almeno fino alla discussione e
  alla verifica condivisa del gruppo.

Queste attivita' sono documentali e possono essere svolte da un normale PC. Non
e' necessaria un'altra run sul cluster per completare il lavoro approvato.

### Esperimenti aggiuntivi: soltanto dopo approvazione umana

Le seguenti idee possono essere proposte, ma non fanno parte della consegna
completata e non devono partire automaticamente:

- calibrazione post-hoc delle probabilita' usando soltanto validation e un
  protocollo dichiarato;
- bootstrap appaiato delle differenze fra CNN, Logistic Regression e
  persistence;
- repliche multi-seed dei modelli deep;
- validazione spaziale con celle o sottoaree mai viste;
- una soglia definita da costi operativi concordati, invece del solo massimo F1;
- nuove feature, architetture o una SVM approssimata/scalabile.

Poiche' il test e' ormai stato osservato piu' volte, un eventuale esperimento
successivo va presentato come analisi secondaria, non come nuovo tentativo di
ottimizzare il risultato finale sullo stesso test.

## Artefatti inclusi

| Percorso | Contenuto |
|---|---|
| [`protocol/data_protocol.json`](protocol/data_protocol.json) | hash sorgente, griglia, split, prevalenze, feature e protocollo dati |
| [`full_tuning/run_metadata.json`](full_tuning/run_metadata.json) | comando, ambiente, commit, job, tempi, stato e vincitore |
| [`full_tuning/tuning_protocol.json`](full_tuning/tuning_protocol.json) | griglia congelata e ruoli di train/validation/test |
| [`full_tuning/validation_tuning.csv`](full_tuning/validation_tuning.csv) | tutte le 19 configurazioni, PR-AUC, epoche e tempi |
| [`full_tuning/selected_hyperparameters.json`](full_tuning/selected_hyperparameters.json) | configurazione selezionata per modello |
| [`full_tuning/selected_thresholds.json`](full_tuning/selected_thresholds.json) | soglia e F1 di validation per modello |
| [`full_tuning/metrics.csv`](full_tuning/metrics.csv) | 60 righe: modelli e baseline, validation/test, annuale/JJA, soglia scelta/0,5 |
| [`full_tuning/model_comparison_full_tuning.csv`](full_tuning/model_comparison_full_tuning.csv) | confronto test annuale delle sei configurazioni finali |
| [`full_tuning/winner.json`](full_tuning/winner.json) | identita' e criterio del vincitore ufficiale |
| [`full_tuning/winner_bootstrap_ci.json`](full_tuning/winner_bootstrap_ci.json) | IC 95% del vincitore con 1.000 bootstrap annuali |
| [`full_tuning/winner_reliability.csv`](full_tuning/winner_reliability.csv) | punti grezzi del reliability diagram |
| [`full_tuning/winner_reliability.png`](full_tuning/winner_reliability.png) | reliability diagram |
| `full_tuning/*_history.json` | loss e PR-AUC per epoca delle sei run deep |
| [`logs/full_tuning_cpu_1953.log`](logs/full_tuning_cpu_1953.log) | log completo e `/usr/bin/time -v` |
| [`MANIFEST.sha256`](MANIFEST.sha256) | checksum di tutti i file versionati dello snapshot |

Non sono inclusi il NetCDF, le matrici preparate e scalate, gli score per ogni
riga, lo scaler e i modelli serializzati. Questi artefatti occupano diversi
gigabyte e restano nella directory del gruppo sul cluster. La loro posizione e'
identificata dai metadati; CSV, JSON, log e hash inclusi sono sufficienti a
verificare tutte le affermazioni numeriche di questo documento.

## Riproduzione

Lo snapshot documentale non contiene le matrici pesanti necessarie a rieseguire
il training. Sul cluster, partendo dalla directory isolata gia' predisposta e
dal commit indicato, il comando equivalente e':

```bash
export ML4CC_GIT_REVISION=103fbaff849336420321ab306b3ce39adc79dcaa
bash "$RUN_ROOT/src/code/heatwave/submit_capitanata_full_tuning_cpu.sh" \
  "$RUN_ROOT" frozen_grid
```

Il job esegue sostanzialmente:

```bash
python -u src/run_capitanata_benchmark.py \
  --prepared-dir prepared \
  --output-dir results/full_tuning_frozen_grid \
  --experiment full_tuning \
  --max-epochs 15 \
  --patience 3 \
  --batch-size 4096 \
  --inference-batch-size 16384 \
  --num-workers 8 \
  --bootstrap 1000
```

Lo script di submit rifiuta directory esterne a
`/home/dlstudenti/mldm/cesari/ml4climate/runs/`, evitando scritture nelle aree
degli altri gruppi. Una nuova esecuzione deve usare un tag e una directory output
nuovi: lo script rifiuta la sovrascrittura di risultati esistenti.

## Verifiche effettuate prima del versionamento

- `run_metadata.json`: `status=completed`, `winner=cnn`, commit e job coerenti;
- log: tutte le 19 configurazioni presenti, bootstrap `1000/1000`, exit `0`;
- JSON: tutti i 13 file JSON importati sono parseabili;
- CSV: `validation_tuning.csv` ha 19 righe, `metrics.csv` 60,
  `model_comparison_full_tuning.csv` 6 e `winner_reliability.csv` 10;
- protocollo: 513 celle e conteggi di tutti gli split coerenti con i CSV;
- checksum: ogni file importato coincide con il corrispondente file remoto;
- nessuna chiave SSH, credenziale VPN o altro segreto e' stato copiato nel repo.

Per ricontrollare lo snapshot dopo il clone:

```bash
cd results/capitanata_full_tuning_20260824_103fbaf
shasum -a 256 -c MANIFEST.sha256
```

Per convertirlo in PDF, se Pandoc e un motore LaTeX sono installati:

```bash
pandoc README.md -o capitanata_full_tuning_20260824.pdf \
  --from gfm --pdf-engine=xelatex
```
