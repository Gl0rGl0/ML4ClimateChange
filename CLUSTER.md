# Cluster T4 (UNIBS – DII) — accesso, stato e come metterci mano

Guida operativa per il **gruppo**. Server GPU del corso (**T4 Station**,
`corso-informatica-t4`) usato per scaricare i dati, addestrare i modelli e valutare.
IP **privato** → serve la **VPN di Ateneo**. Guida SLURM originale: Ivan Serina
(`ivan.serina@unibs.it`).

> I **segreti non stanno nel repo**: password VPN, chiave SSH privata e API key CDS si
> passano fuori dal repo (nel gruppo). Qui c'è solo *come* accedere e controllare.

---

## Stato attuale

Il caso di studio è il **Capitanata / Gargano (Puglia)** — la piana di Foggia, cioè il
*Capitanata Coastal Irrigation District*, l'unico sito italiano reale del progetto
**AI4WATER**. Ci costruiamo sopra l'early-warning ondate di calore già validato sul Po.

**I download sono FINITI** (agosto 2026): ERA5-Land 0.1° `tmax/tmin/tmean` **1950–2024**
(225 file) + geopotenziale **z500** 1950–2024 (75 file), verificati senza buchi né file
troncati. Il watchdog che li teneva vivi si è auto-rimosso a completamento.

La valutazione omogenea finale e' **conclusa**. Il job CPU `1953` ha eseguito il
full tuning dei sei modelli scalabili su 11.425.023 righe: 19 configurazioni,
selezione validation-only, test finale e 1.000 bootstrap. E' terminato il 24
agosto 2026 in `7h09m41s`, exit status `0`, con picco di circa `33,2 GiB`.
Artefatti e rapporto completo sono in
[`results/capitanata_full_tuning_20260824_103fbaf/`](results/capitanata_full_tuning_20260824_103fbaf/).

I passaggi principali eseguiti sul cluster sono:

| Cosa | Comando | Esito |
|---|---|---|
| Merge 300 file → 1 NetCDF | `merge_capitanata.sbatch` | fatto → `data/era5land_capitanata_1950_2024.nc` (96 MB) |
| Valutazione 75 anni, label Perkins & Alexander | `eval_capitanata.sbatch --label pa` | fatto → `logs/eval_1828.log` |
| Valutazione 75 anni, label piatta (confronto col Po) | `eval_capitanata.sbatch --label flat` | `logs/eval_1830.log` |
| Preparazione benchmark omogeneo | job `1947` | fatto → 11,4 M train + validation/test comuni |
| Benchmark reduced, inclusa SVM | job `1950` | fatto → 50.000 righe comuni |
| Pilot full | job `1951` | fatto → sei modelli, parametri scelti sul reduced |
| Full tuning finale | job `1953` | fatto → sei modelli, 19 configurazioni sul full |

- Workspace: `~/cesari/ml4climate/` (account condiviso `mldm` → ognuno la sua cartella).
- Codice, tutto versionato in `code/heatwave/`: `download_capitanata.py`, `download_z500.py`,
  `merge_capitanata.py`, `labels.py`, i due `.sbatch`, `dl_status.sh` (monitor download).
- Dati: `data/gargano/` (temperature grezze), `data/z500/` (z500 grezzo),
  `data/era5land_capitanata_1950_2024.nc` (il file che usa la pipeline).

**Prossimo passo**: nessun altro calcolo e' richiesto sul cluster. Restano
l'allineamento di elaborato/slide ai risultati canonici e la preparazione
dell'orale, eseguibili in locale. Gli artefatti pesanti del run vanno conservati
nella sola directory del gruppo almeno fino alla discussione.

---

## 1. Accesso rapido

```bash
# a) VPN di Ateneo — in una finestra Terminal dedicata, lasciala aperta
sudo openvpn --config /percorso/profile-userlocked-<utente>.ovpn   # user/pass di Ateneo
#   attendi "Initialization Sequence Completed";  verifica:  ping 10.20.30.43

# b) SSH al cluster — account condiviso del corso, autenticazione a chiave
ssh -i <chiave_privata> mldm@10.20.30.43
```

**VPN**: server `openvpn.unibs.it` (UDP 1194 / TCP 443). Profilo `.ovpn` "userlocked" personale
(portale VPN UNIBS o app OpenVPN Connect) + credenziali di Ateneo. CLI: `brew install openvpn`.

**SSH**: account **`mldm`** (key-auth, niente password). Per aggiungere una chiave nuova, inviare
la **pubblica** a `ivan.serina@unibs.it`, oggetto *"DeepLearning and Architectures server
request"*. La privata del gruppo si condivide fuori dal repo.

---

## 2. Controllare lo stato (da locale, senza entrare)

```bash
CL="ssh -i <chiave> mldm@10.20.30.43"

$CL 'squeue -u mldm'                                    # i miei job: R = running, PD = in coda
$CL 'ls -t ~/cesari/ml4climate/logs/ | head'            # log più recenti
$CL 'tail -30 ~/cesari/ml4climate/logs/eval_<jobid>.log'
```

Un job **finito** sparisce da `squeue`: se non c'è più, guarda la coda del suo log. In fondo a
ogni log di valutazione ci sono tempo trascorso e picco di memoria (`/usr/bin/time -v`), utili
per tarare le richieste dei job successivi.

I job **non dipendono dal tuo PC**: puoi chiudere tutto e riprendere i risultati dopo.

### Recuperare i risultati a job finito

```bash
scp -i <chiave> mldm@10.20.30.43:'~/cesari/ml4climate/logs/eval_<jobid>.log' data/
scp -i <chiave> mldm@10.20.30.43:'~/cesari/ml4climate/images/early_warning/*.png' images/early_warning/
scp -i <chiave> mldm@10.20.30.43:'~/cesari/ml4climate/data/era5land_capitanata_1950_2024.nc' data/
```

---

## 3. Lanciare una valutazione

```bash
cd ~/cesari/ml4climate

# label Perkins & Alexander (P90 per giorno-dell'anno) — la definizione principale
sbatch code/heatwave/eval_capitanata.sbatch \
    --data data/era5land_capitanata_1950_2024.nc --train-end 2010 --val-end 2017 \
    --label pa --float32 --bootstrap 1000 --leads 3 --img-suffix _capitanata

# label piatta (P90 unico sul train) — confrontabile con i run storici sul Po
sbatch code/heatwave/eval_capitanata.sbatch ... --label flat ... --img-suffix _capitanata_flat

scancel <jobid>     # per fermarne uno
```

Gli `.sbatch` accettano qualunque opzione di `honest_eval.py` e la inoltrano. Le direttive
`#SBATCH` nel file si sovrascrivono da riga di comando: `sbatch --mem=64G --time=06:00:00 ...`.

**Costi misurati** (griglia piena 513 celle di terra, 27.394 giorni, bootstrap 1000):
~**1h15m** e **23 GB** di picco con 8 CPU. Richiedere `--mem=32G` è sufficiente.

---

## 4. Convivenza sul nodo (è condiviso)

Il cluster serve tutto il corso e c'è un solo nodo: qualunque cosa gira, la vedono tutti.

- **Niente lavoro pesante sul login node**: merge, training e valutazioni passano da `sbatch`.
  (I download erano l'eccezione motivata: I/O e attesa in coda, non calcolo.)
- **Niente GPU se non serve**. La pipeline di valutazione è scikit-learn, gira su CPU: chiedere
  `--gres=gpu:1` bloccherebbe una delle 2 T4 senza usarla. Serve solo per la LSTM/PyTorch.
- **Thread BLAS limitati ai core allocati** (`OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, già negli
  `.sbatch`): senza, numpy ne apre uno per core fisico e ruba CPU agli altri job.
- **Chiedere risorse misurate, non a occhio**: si guarda il picco nel log del run precedente.
- **Pulire**: i file temporanei di prova si cancellano a fine lavoro (la guida del corso chiede
  esplicitamente di rimuovere i propri dati quando si è finito).
- Partizione: `debug` (default, max 30 min) per le prove corte, `batch` (2 giorni) per i run veri.

---

## 5. Risorse & SLURM

- **64 vCPU (2× Xeon Gold 6252N), 251 GB RAM, 1× NVIDIA Tesla T4 (16 GB)**; ~590 GB liberi.
  Ubuntu 22.04, CUDA 12.6. VM condivisa (RAM e CPU in parte usate da altri).
- Partizioni: `debug` (default, 30 min) · `batch` (2 g) · `long` (14 g) · `verylong` (illimitata)
  · `dii-corsi`. **L'accounting SLURM è disattivo** → `sacct` non dà consumi, per quello i job
  usano `/usr/bin/time -v`.
- Ambiente Python: venv in **`~/cesari/venv`** (Python 3.10; il sistema è nudo). Contiene
  numpy/pandas/xarray/netCDF4/scikit-learn/matplotlib + cdsapi. Le versioni non coincidono con
  `requirements.txt` (Python 3.13 in locale) → possibili differenze sull'ultima cifra decimale.
- **tmux/screen non ci sono**: fuori da SLURM si usa `nohup`.
- Esempio di job GPU (per la LSTM, non per la valutazione):
  ```bash
  #SBATCH --gres=gpu:1 --partition=batch --mem=96000 --time=120
  source ~/.bashrc && python train.py
  ```

---

## 6. Credenziali CDS (solo se servono altri download)

I download leggono `~/.cdsapirc` (account 1) o un file `cds_*.rc` (`url:` + `key:`, permessi
`600`, letto via env `CDSAPI_KEY` dai launcher). API key personale Copernicus CDS; vanno accettate
**due licenze** sulla pagina del dataset (*Copernicus Products* + *CC-BY*), altrimenti le richieste
danno `403 required licences not accepted`. Il login node ha internet in uscita.

Stato dei download con `bash code/heatwave/dl_status.sh` (mostra 225/225 e 75/75: tutto fatto).
Il collo di bottiglia era la coda CDS (~2–3 h per richiesta), per questo erano parallelizzati su
2 account; ogni account regge 1 richiesta alla volta.

---

## Dettaglio dati — perché così

**Temperature.** ERA5-Land **0.1°** giornaliero, `tmax/tmin/tmean`, box `[N 43, W 14, S 40, E 17.5]`
(piana di Foggia + Gargano con margine), **1950–2024**. ERA5-Land è *land-only* → le celle a mare
sono NaN: sulle 1116 della griglia, **513 sono di terra** e la pipeline scarta le altre.

**Z500.** Geopotenziale a 500 hPa da ERA5 pressure-levels (0.25°), box **sinottico** più largo
`[N 55, W -5, S 32, E 28]` (Europa/Med centrale), daily_mean, 1950–2024. Esiste solo in quota
(ERA5-Land e Open-Meteo non ce l'hanno) → è la firma *causale* del blocco anticiclonico.
Il blocco è un fenomeno di **scala sinottica, non di cella**: `merge_capitanata.py` lo riduce a un
**indice regionale** (media pesata per cos(lat) sul box `N46 E22 S36 W10`), una serie giornaliera
che la pipeline ripete su tutte le celle. Evita di duplicare 513 volte la stessa informazione.

**Perché 75 anni.** Intervalli di confidenza stretti e robustezza tra epoche: è la finestra di test
lunga che stringe i CI.

**Perché a blocchi.** 1 richiesta per (anno, statistica): il CDS ha un tetto di costo (1 anno orario
≈ 52k campi) e accetta una statistica per richiesta. Volume totale piccolo (~0.8 GB grezzi).
