# Cluster T4 (UNIBS – DII) — accesso, stato e come metterci mano

Guida operativa per il **gruppo**. Server GPU del corso (**T4 Station**,
`corso-informatica-t4`) usato per scaricare i dati, addestrare i modelli e valutare.
IP **privato** → serve la **VPN di Ateneo**. Guida SLURM originale: Ivan Serina
(`ivan.serina@unibs.it`).

> I **segreti non stanno nel repo**: password VPN, chiave SSH privata e API key CDS si
> passano fuori dal repo (nel gruppo). Qui c'è solo *come* accedere e controllare.

---

## Cosa stiamo facendo (situazione attuale)

Abbiamo spostato il caso di studio dal **Po** al **Capitanata / Gargano (Puglia)** — il sito
italiano reale del progetto **AI4WATER** (*Capitanata Coastal Irrigation District*). Sul cluster
sono in corso **due download** che alimentano l'early-warning ondate di calore:

- **Temperature** ERA5-Land 0.1° (`tmax/tmin/tmean`, 1950–2024) → label heatwave + feature termiche;
- **Z500** (geopotenziale 500 hPa, ERA5 pressure-levels, 1950–2024) → predittore *causale* del
  blocco anticiclonico che causa le ondate.

Girano da soli in background: **4 processi su 2 account CDS** (ogni account fa metà temperature +
metà z500 → ~2× la velocità), **resumabili**, e un **watchdog** (cron ogni 10 min) li rilancia se
muoiono e si auto-rimuove a fine lavoro. **Non serve presidiarli**; si controlla con un comando.
Il collo di bottiglia è la coda CDS (~2 h/richiesta) → ETA indicativa **~10–12 giorni** per tutto.

- Workspace: `~/cesari/` (account condiviso `mldm` → ognuno la sua cartella).
- Script (versionati in `code/heatwave/`): `download_capitanata.py` (temp), `download_z500.py`,
  `dl_status.sh` (monitor).
- Dati: `~/cesari/ml4climate/data/gargano/` (temperature) e `data/z500/`.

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

## 2. Controllare lo stato (un comando)

Da **locale**, senza nemmeno entrare:

```bash
ssh -i <chiave> mldm@10.20.30.43 'bash ~/cesari/ml4climate/dl_status.sh'
```

oppure, una volta dentro: `bash ~/cesari/ml4climate/dl_status.sh`. Mostra:

```
processi   : 4/4 attivi (temps-A/B + z500-A/B, 2 account CDS in parallelo)
temperature: [####................] 20%   45/225 file
z500       : [##..................] 12%    9/75 file
-- coda corrente per stream --
  temps-A  [download] 2015 daily_mean ...
  temps-B  [download] 1975 daily_minimum ...
  z500-A   [download] z500 2016 ...
  z500-B   [download] z500 1979 ...
```

In diretta:  `tail -f ~/cesari/ml4climate/logs/download.log` (o `download_B.log`, `z500_A.log`, `z500_B.log`).

---

## 3. Metterci mano (come gira, riprendere, fermare)

**4 processi** in parallelo su **2 account CDS** (ogni account = metà temperature + metà z500):

| Stream | Cosa | Anni | Account | Log | Rilancio manuale |
|---|---|---|---|---|---|
| temps-A | temperature | 2024→1989 | 1 (`~/.cdsapirc`) | `download.log`   | `bash avvio_A.sh` |
| temps-B | temperature | 1988→1950 | 2 (`cds_B.rc`)    | `download_B.log` | `bash avvio_B.sh` |
| z500-A  | z500        | 2024→1988 | 1                 | `z500_A.log`     | `bash avvio_z500_A.sh` |
| z500-B  | z500        | 1987→1950 | 2                 | `z500_B.log`     | `bash avvio_z500_B.sh` |

Un **watchdog** (`crontab -l` per vederlo, ogni 10 min → `logs/watchdog.log`) rilancia da solo
qualunque stream muoia — anche dopo un riavvio del nodo — e si **auto-rimuove** a completamento
(225 temp + 75 z500). Quindi in genere **non devi fare niente**.

```bash
cd ~/cesari/ml4climate

# FERMARE DAVVERO (altrimenti il watchdog li rilancia entro 10 min):
crontab -l | grep -v watchdog.sh | crontab -      # 1) togli il watchdog
pkill -f 'download_capitanata\|download_z500'      # 2) ferma i processi

# far ripartire tutto:  reinstalla il watchdog (rilancia lui i 4) — vedi logs/watchdog.log
# far ripartire uno:    bash avvio_<stream>.sh      (es. avvio_z500_B.sh)
# fermare uno solo:     kill <PID>                   (PID da: pgrep -af download_)
```

Se un anno fallisce (rete/coda) perde solo quel file e lo riprende al giro dopo. Ordine
**newest-first** (i dati certi 1981+ arrivano prima; 1950–1980, se assenti, falliscono in coda
senza bloccare il resto).

---

## 4. Accelerare: aggiungere il proprio account CDS

Il collo di bottiglia è il numero di **account CDS**: ognuno regge **1 richiesta in parallelo**.
Ora usiamo 2 account (→ 2 in parallelo). Un 3º account velocizza tutto. Per aggiungere il tuo:

1. **Account Copernicus** su `cds.climate.copernicus.eu` (gratis) → in *Your profile* copia la
   tua **Personal Access Token / API key**.
2. **Accetta le 2 licenze** (una volta sola): apri la pagina del dataset *ERA5-Land daily
   statistics derived* → tab **Download** → *manage licences* → accetta **"Licence to use
   Copernicus Products"** e **"CC-BY"**. (Senza, le richieste danno `403 required licences not
   accepted`.) Stessa cosa vale per il dataset pressure-levels dello z500.
3. **Passa la key** a chi gestisce il setup: si crea un `cds_C.rc` (permessi 600) + un launcher e
   si **ri-bilanciano gli anni** sui 3 account. Gli script accettano gli anni come argomenti e la
   key via env `CDSAPI_KEY`, quindi basta assegnare a ogni account una fetta di anni disgiunta
   (es. `CDSAPI_KEY=<key> python download_capitanata.py 2024 2023 ...`).

---

## 5. Credenziali CDS (per i download)

I download leggono `~/.cdsapirc` (account 1) o un file `cds_*.rc` (`url:` + `key:`, permessi
`600`, letto via env `CDSAPI_KEY` dai launcher). API key personale Copernicus CDS. Il login node
ha internet in uscita (verificato: HTTP 200 verso il CDS).

---

## 6. Risorse & SLURM (per il training, dopo)

- **64 vCPU (2× Xeon Gold 6252N), 251 GB RAM, 1× NVIDIA Tesla T4 (16 GB)**; ~584 GB liberi.
  Ubuntu 22.04, CUDA 12.6. È una VM condivisa (RAM in parte usata da altri).
- Scheduler **SLURM**. Partizioni: `debug` (default, 30 min) · `batch` (2 g) · `long` (14 g) ·
  `verylong` (illimitata) · `dii-corsi`.
- Job GPU: script `.job` + `sbatch`, stato `squeue`, stop `scancel`. Esempio minimo:
  ```bash
  #SBATCH --gres=gpu:1 --partition=batch --mem=96000 --time=120
  source ~/.bashrc && python train.py
  ```
- **I download NON usano SLURM** (I/O + attesa coda, non GPU): girano sul login node in `nohup`,
  tenuti vivi dal watchdog via cron.

---

## Dettaglio dati — perché così

**Temperature.** ERA5-Land **0.1°** giornaliero, `tmax/tmin/tmean`, box `[N 43, W 14, S 40, E 17.5]`
(piana di Foggia + Gargano con margine; si sottocampiona per i label), **1950–2024**. NB:
ERA5-Land è *land-only* → celle a mare sono NaN (la pipeline le maschera).

**Z500.** Geopotenziale a 500 hPa da ERA5 pressure-levels (0.25°), box **sinottico** più largo
`[N 55, W -5, S 32, E 28]` (Europa/Med centrale), daily_mean, 1950–2024. Esiste solo in quota
(ERA5-Land/Open-Meteo non lo hanno) → è la firma *causale* del blocco anticiclonico.

**Perché 75 anni.** Come nel run Po: intervalli di confidenza stretti e robustezza tra epoche;
la finestra di test lunga è ciò che stringe i CI.

**Perché a blocchi.** 1 richiesta per (anno, statistica): il CDS ha un tetto di costo (1 anno
orario ≈ 52k campi) e accetta una statistica per richiesta. Volume totale piccolo (~0.5 GB): il
collo di bottiglia è la **coda CDS**, per questo parallelizziamo su più account.
