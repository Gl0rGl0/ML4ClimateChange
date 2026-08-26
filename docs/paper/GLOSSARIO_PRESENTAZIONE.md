# Glossario Termini e Acronimi per la Presentazione

Guida rapida slide per slide con la spiegazione sintetica (una riga per termine) di tutti i concetti, acronimi e simboli tecnici utili per l'esposizione orale e le domande della commissione.

---

### Slide 1 — Titolo e Informazioni Generali
- **Copernicus**: Programma spaziale dell'Unione Europea che fornisce dati di osservazione della Terra e rianalisi climatiche globali ad accesso aperto.
- **ERA5**: Rianalisi atmosferica globale di quinta generazione dell'ECMWF (European Centre for Medium-Range Weather Forecasts) a risoluzione di 0.25° (~28 km).
- **ERA5-Land**: Rianalisi dedicata alla sola superficie terrestre a risoluzione aumentata di 0.1° (~9 km), derivata da ERA5 ma isolata dalle celle marine.
- **AI4WATER**: Progetto di ricerca europeo e traccia d'esame per l'ottimizzazione dell'uso irriguo e la gestione delle risorse idriche su open data.
- **Capitanata**: Piana agricola e distretto irriguo in provincia di Foggia (Puglia), soggetta a forte stress idrico ed estremi di calore estivi.

---

### Slide 2 — Definizione del Problema e Obiettivi
- **Early-Warning**: Sistema di allerta precoce progettato per anticipare un evento critico (ondata di calore) prima che si manifesti sul territorio.
- **Lead Time ($+3$ giorni)**: Orizzonte temporale di previsione, ovvero l'anticipo operativo con cui viene emesso l'allarme rispetto all'evento target.
- **Data Leakage (Contaminazione dei dati)**: Errore metodologico in cui informazioni appartenenti al set di test o al futuro entrano nel training o nel preprocessing.
- **Classificazione Binaria**: Task supervisionato in cui l'output è una decisione dicotomica ($y=1$ ondata di calore in corso, $y=0$ condizioni ordinarie).

---

### Slide 3 — Dati Climatici Copernicus e Dominio Spaziale
- **$T_{max}, T_{min}, T_{mean}$**: Temperatura massima, minima e media giornaliera misurate a 2 metri dal suolo, espresse in Kelvin convertite in °C.
- **$Z_{500}$ (Geopotenziale a 500 hPa)**: Quota geometrica (in metri o $m^2/s^2$) a cui la pressione atmosferica scende a 500 hPa (~5.500 m di altitudine).
- **Indice Regionale Sinottico**: Media pesata per il coseno della latitudine di $Z_{500}$ sul Mediterraneo centro-occidentale per catturare la cupola anticiclonica su scala europea.
- **Risoluzione $0.1^\circ$ vs $0.25^\circ$**: Passo di griglia chilometrico dei dataset Copernicus (ERA5-Land a ~9-11 km, ERA5 a ~25-30 km).
- **Cella-Giorno**: Singola istanza statistica (riga) definita da una specifica coordinata spaziale (cella di griglia) in una data specifica.
- **Correlazione Spaziotemporale**: Dipendenza statistica tra osservazioni vicine nello spazio o nel tempo che viola l'ipotesi di campioni indipendenti e identicamente distribuiti (i.i.d.).

---

### Slide 4 — Definizione del Target e Feature Engineering
- **CTX90pct**: Indice standard di ondata di calore (Perkins & Alexander) basato sul superamento del 90° percentile giornaliero per $\ge 3$ giorni consecutivi.
- **Percentile 90 ($P90$)**: Valore termico soglia superato solo nel 10% dei giorni storici per quel dato periodo dell'anno.
- **Finestra Climatologica Mobile ($\pm 15$ gg)**: Intervallo circolare di 31 giorni centrato sul giorno corrente per accumulare campioni storici sufficienti a stimare $P90$.
- **Heat Margin ($T_{max} - P90$)**: Distanza termica in gradi Celsius tra la temperatura massima osservata e la soglia critica del giorno.
- **Escursione Termica ($T_{max} - T_{min}$)**: Differenza di temperatura giornaliera, indicatore di stabilità atmosferica e forte irraggiamento solare.
- **Blocco Anticiclonico (Promontorio Subtropicale)**: Struttura di alta pressione in quota che devia le perturbazioni e comprime l'aria al suolo scaldandola (*heat dome*).
- **$\sin(doy)$ e $\cos(doy)$**: Codifica trigonometrica ciclica del *Day of Year* (1–365) per garantire continuità temporale tra il 31 dicembre e il 1 gennaio.
- **Finestra $t-9 \dots t-3 \to t$**: Sequenza di 7 giorni di input osservati ($t-9$ a $t-3$) usata per predire lo stato target al giorno $t$ (3 giorni di anticipo).

---

### Slide 5 — Partizionamento Temporale e Shift di Prevalenza
- **Split Temporale**: Separazione cronologica rigida in Train (1950–2010), Validation (2011–2017) e Test (2018–2024) per simulare l'impiego operativo futuro.
- **Prevalenza**: Rapporto tra il numero di campioni positivi ($y=1$) e il totale delle istanze in un dato set di dati.
- **Distribution Shift (Shift Climatico)**: Cambiamento della distribuzione dei dati nel tempo (la prevalenza passa da 4.7% a 14.8% a causa del riscaldamento recente).
- **Climatologia Train-Only**: Medie e percentili stimati esclusivamente sul periodo 1950–2010 e applicati senza ricalibrazione a validation e test per evitare leakage.

---

### Slide 6 — Modelli Confrontati e Scalabilità Computazionale
- **Logistic Regression**: Classificatore lineare con funzione sigmoide, regolarizzazione $L_2$ e bilanciamento dei pesi di classe.
- **Decision Tree**: Albero decisionale che crea partizioni ortogonali nello spazio delle feature con vincoli su profondità massima (`max_depth`) e foglie minime (`min_samples_leaf`).
- **Random Forest**: Insieme (*ensemble*) di 100 alberi decisionali addestrati con bagging e campionamento casuale delle feature.
- **SVM RBF**: Support Vector Machine con kernel a base radiale gaussiana per generare superfici decisionali non lineari complesse.
- **LSTM (Long Short-Term Memory)**: Rete neurale ricorrente dotata di celle di memoria e porte (*gates*) per apprendere dipendenze temporali nei 7 giorni.
- **1D-CNN (Convolutional Neural Network 1D)**: Rete neurale che applica filtri convoluzionali scorrevoli lungo l'asse temporale per estrarre feature locali di trend termico.
- **BiLSTM + Self-Attention**: Rete LSTM bidirezionale combinata con un meccanismo di auto-attenzione per pesare l'importanza relativa dei 7 giorni passati.
- **Benchmark Reduced (50k)**: Esperimento su campione ridotto e stratificato da 50.000 righe per consentire il confronto con la computazionalmente onerosa SVM.
- **Benchmark Full (11.4M)**: Esperimento su tutte le 11.425.023 righe di train per valutare i modelli scalabili su larga scala.
- **Early Stopping**: Criterio di arresto anticipato dell'addestramento neurale quando l'AP su validation smette di migliorare per un certo numero di epoche (`patience=3`).

---

### Slide 7 — Protocollo di Tuning e Valutazione
- **Grid Search Compatta**: Esplorazione sistematica e discreta di uno spazio predefinito di iperparametri (19 configurazioni complessive).
- **AP su Validation (Criterio di Selezione)**: Metrica primaria utilizzata per determinare la configurazione ottimale di ciascun modello prima di accedere al test.
- **Soglia Decisionale ($Th_{opt}$)**: Valore di probabilità di taglio scelto su validation per massimizzare il punteggio $F_1$ su classi sbilanciate.
- **Test Set Congelato**: Isolamento completo dei dati 2018–2024, valutati una sola volta a valle del congelamento di iperparametri e soglie.

---

### Slide 8 — Selezione dei Modelli su Validation (2011–2017)
- **Parametro $C$**: Inverso del coefficiente di regolarizzazione in Logistic Regression (valori più alti come $C=3$ riducono la penalizzazione dei pesi).
- **Learning Rate ($lr$)**: Tasso di apprendimento dell'ottimizzatore (es. Adam) che controlla l'ampiezza del passo di aggiornamento dei gradienti.
- **Hidden Size**: Numero di neuroni/unità nello stato nascosto degli strati convoluzionali o ricorrenti (es. 32 o 64 unità).
- **AP Val $0.3401$**: Punteggio di Average Precision ottenuto dalla 1D-CNN, risultato il più alto tra tutte le 19 configurazioni su validation.

---

### Slide 9 — Risultati sul Test Set (2018–2024)
- **Precision (Precisione)**: Frazione di allarmi emessi che corrispondono a vere ondate di calore ($TP / (TP + FP)$).
- **Recall (Richiamo / Sensibilità)**: Frazione di ondate di calore reali che il sistema è riuscito a intercettare ($TP / (TP + FN)$).
- **$F_1$-Score**: Media armonica tra Precision e Recall calcolata a una specifica soglia decisionale ($2 \cdot P \cdot R / (P + R)$).
- **ROC-AUC**: Area sotto la curva ROC (True Positive Rate vs False Positive Rate) che misura la separabilità globale su tutte le soglie possibili.
- **AP / PR-AUC (Average Precision)**: Area sotto la curva Precision-Recall, metrica primaria per problemi sbilanciati il cui baseline casuale è la prevalenza.
- **Generalizzazione**: Capacità di un modello addestrato nel passato (1950–2010) di mantenere buone prestazioni su dati futuri (2018–2024).

---

### Slide 10 — Confronto con Baseline e Analisi Estiva (JJA)
- **Baseline di Persistenza ($+3$ gg)**: Regola euristica che prevede per il giorno $t$ lo stesso stato termico osservato 3 giorni prima a $t-3$.
- **Baseline di Climatologia DOY**: Regola che assegna come score la frequenza storica positiva del corrispondente giorno dell'anno (*Day of Year*).
- **Majority Baseline**: Classificatore banale (*no-skill*) che predice costantemente la classe maggioritaria ($y=0$).
- **JJA (June-July-August)**: Trimestre meteorologico estivo (giugno, luglio, agosto) in cui si concentra la massima domanda irrigua e il rischio canicola.
- **Trade-off Recall vs Falsi Allarmi**: Scambio operativo per cui aumentare la Recall (83.0% per 1D-CNN) comporta l'accettazione di un maggior numero di falsi positivi.

---

### Slide 11 — Calibrazione degli Score e Reliability Diagram
- **Brier Score**: Errore quadratico medio tra le probabilità previste dal modello e gli esiti binari reali ($0$ o $1$).
- **Brier Skill Score (BSS)**: Guadagno percentuale del Brier Score del modello rispetto al riferimento climatologico ($BSS > 0$ migliora, $BSS < 0$ peggiora la climatologia).
- **Reliability Diagram (Curva di Calibrazione)**: Grafico che confronta le probabilità predette suddivise in intervalli (*bins*) con la reale frequenza empirica osservata.
- **Sovrastima degli Score**: Distorsione per cui il modello prevede confidenze molto alte (es. 93%) a fronte di una frequenza reale molto più bassa (es. 44%).
- **Bilanciamento di Classe (`class_weight='balanced'`)**: Assegnazione di pesi maggiori alla classe rara durante la loss per forzare il ranking, a scapito della calibrazione naturale.
- **Calibrazione Post-Hoc**: Trasformazione matematica a posteriori (es. Platt Scaling sigmoideo o Regressione Isotonica monotona) per ricalibrare gli score continui in probabilità affidabili.

---

### Slide 12 — Sintesi Comparativa dei Criteri
- **Trade-off Multicriterio**: Assenza di un modello dominante su tutti gli aspetti (1D-CNN vince su protocollo e richiamo estivo; LogReg su ranking futuro).
- **Funzione di Costo Asimmetrica**: Matrice economica reale in cui il costo di un falso negativo (mancata allerta $\to$ raccolto perso) è maggiore del falso positivo (falso allarme $\to$ irrigazione superflua).

---

### Slide 13 — Limiti dell'Approccio
- **Autocorrelazione Spaziale**: Dipendenza fisica per cui due celle contigue a distanza di 10 km presentano temperature fortemente correlate, riducendo i gradi di libertà effettivi.
- **Singolo Seed**: Utilizzo di un solo seme casuale per configurazione, che non permette di quantificare la varianza stocastica legata all'inizializzazione dei pesi.
- **Generalizzazione Temporale vs Spaziale**: Il modello è validato su anni futuri nelle medesime 513 celle, ma non è testato su territori geografici completamente nuovi (*leave-cells-out*).

---

### Slide 14 — Conclusioni
- **Pipeline End-to-End**: Flusso computazionale completo dall'acquisizione dei file grezzi NetCDF fino all'inferenza e alla valutazione finale.
- **Predittore Sinottico ($Z_{500}$)**: Variabile fisica in quota che anticipa la dinamica atmosferica al suolo, garantendo robustezza predittiva a modelli semplici come la regressione logistica.

---

### Slide 15 — Appendice 1 · Esecuzione su Cluster e Riproducibilità
- **SLURM**: Gestore di code e allocatore di risorse computazionali utilizzato per distribuire i job di calcolo sui nodi del cluster universitario.
- **Job ID (Job 1953)**: Identificativo univoco del processo batch sottomesso ed eseguito sul cluster.
- **Wall-Clock Time (7 h 09 min)**: Tempo fisico reale trascorso dall'inizio alla fine dell'esecuzione del job.
- **CPU Media (1915%)**: Percentuale di utilizzo cumulativo dei processori, equivalente a circa 19.15 core costantemente impiegati in parallelo.
- **Max RSS (Resident Set Size, 33.2 GiB)**: Quantità massima di memoria RAM fisica effettivamente occupata dal processo durante l'addestramento.
- **SHA-256**: Algoritmo crittografico di hashing che genera un'impronta digitale univoca a 64 caratteri esadecimali per verificare che i file non siano stati alterati.

---

### Slide 16 — Appendice 2 · Metriche di Valutazione
- **Falsi Positivi ($FP$)**: Allarmi emessi dal modello per giorni in cui l'ondata di calore non si è verificata.
- **Falsi Negativi ($FN$)**: Ondate di calore reali non intercettate dal sistema (mancati allarmi).
- **Curva Precision-Recall**: Curva parametrica al variare della soglia decisionale che descrive il trade-off tra qualità degli allarmi ed esaustività.
- **No-Skill Level**: Livello di prestazione atteso da un classificatore casuale privo di capacità predittiva (pari alla prevalenza per AP/PR-AUC, pari a 0.5 per ROC-AUC).

---

### Slide 17 — Appendice 3 · Griglia di Tuning Completo
- **Spazio degli Iperparametri**: Insieme discreto di tutte le combinazioni di parametri architetturali e di ottimizzazione testate nel benchmark.
- **Adam**: Algoritmo di ottimizzazione stocastica basato sulla stima adattiva dei momenti del gradiente del primo e secondo ordine.
- **`BCEWithLogitsLoss`**: Funzione di costo per classificazione binaria che combina uno strato sigmoide con la *Binary Cross Entropy* per stabilità numerica.

---

### Slide 18 — Appendice 4 · Stima dell'Incertezza Bootstrap
- **Block Bootstrap Annuale**: Tecnica non parametrica di ricampionamento con reinserimento applicata a interi blocchi annuali per preservare la correlazione spaziale e la stagionalità.
- **Repliche Bootstrap (1.000)**: Numero di dataset sintetici generati per calcolare la distribuzione empirica e la varianza delle metriche.
- **Intervallo di Confidenza al 95% ($[CI_{lower}, CI_{upper}]$)**: Intervallo statistico entro cui ricade il 95% delle stime calcolate sulle 1.000 repliche bootstrap.
