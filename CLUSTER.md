# Cluster T4 (UNIBS – DII) — accesso, stato e come metterci mano

Guida operativa per il **gruppo**. Server GPU del corso (**T4 Station**,
`corso-informatica-t4`) usato per scaricare i dati, addestrare i modelli e valutare.
IP **privato** → serve la **VPN di Ateneo**. Guida SLURM originale: Ivan Serina
(`ivan.serina@unibs.it`).

> I **segreti non stanno nel repo**: password VPN, chiave SSH privata e API key CDS si
> passano fuori dal repo (nel gruppo). Qui c'è solo *come* accedere e controllare.

---

## Cosa stiamo facendo (in una riga)

Abbiamo spostato il caso di studio dal **Po** al **Capitanata / Gargano (Puglia)** — il sito
italiano reale del progetto **AI4WATER** (*Capitanata Coastal Irrigation District*). Sul
cluster è in corso il **download dei dati climatici ERA5-Land 0.1° (1950–2024)** che serviranno
per l'early-warning ondate di calore. È un download lungo (coda CDS) ma leggero: gira da solo,
resumabile, e lo si controlla con un comando (vedi sotto).

- Workspace: **`~/cesari/`** sul cluster (account condiviso `mldm` → ognuno la sua cartella).
- Script download: `~/cesari/ml4climate/download_capitanata.py` (versionato in
  `code/heatwave/`).
- Dati in arrivo: `~/cesari/ml4climate/data/gargano/`.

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

## 2. Controllare lo stato del download (facile)

Un comando, da **locale** (senza nemmeno entrare):

```bash
ssh -i <chiave> mldm@10.20.30.43 'bash ~/cesari/ml4climate/dl_status.sh'
```

oppure una volta dentro col SSH: `bash ~/cesari/ml4climate/dl_status.sh`. Mostra:

```
processo   : IN CORSO
avanzamento: [########............] 42%   (95/225 file)
  maximum  : 40 / 75 anni
  minimum  : 33 / 75 anni
  mean     : 22 / 75 anni
mancanti   : 130  (es: 1972/min 1972/mea ...)
-- ultime righe log --
```

Per seguire in diretta:  `tail -f ~/cesari/ml4climate/logs/download.log`

---

## 3. Metterci mano (avviare / riprendere / fermare)

Girano **due processi in parallelo su due account CDS distinti** (~2× la velocità):
**A** = anni recenti (account in `~/.cdsapirc`, log `download.log`) · **B** = anni vecchi
1988→1950 (2º account in `cds_B.rc`, log `download_B.log`). Entrambi in `nohup` (tmux/screen
assenti), sopravvivono alla disconnessione, **resumabili** (saltano i file già scaricati).

```bash
cd ~/cesari/ml4climate

# RILANCIARE A (anni recenti)
nohup ~/cesari/venv/bin/python download_capitanata.py > logs/download.log 2>&1 &

# RILANCIARE B (anni vecchi, 2º account — legge la key da cds_B.rc)
bash avvio_B.sh

# GUARDARE
bash dl_status.sh              # stato + % (mostra entrambi i processi)
tail -f logs/download.log     # A in diretta;  logs/download_B.log per B

# FERMARE tutto:   pkill -f download_capitanata
# Fermare solo uno: kill <PID>   (PID da: pgrep -af download_capitanata)
```

Se un anno fallisce (rete/coda), **non è un problema**: perde solo quel file e lo riprende al
rilancio. L'ordine è **dal più recente al più vecchio** (i dati certi 1981–2024 arrivano prima;
gli anni vecchi 1950–1980, se non disponibili in ERA5-Land, falliscono in coda senza bloccare).

---

## 4. Risorse & SLURM (per il training, dopo)

- **64 core, 251 GB RAM, 1× NVIDIA Tesla T4 (15 GB)**. ~587 GB liberi su `/home/dlstudenti`.
- Scheduler **SLURM**. Partizioni: `debug` (default, 30 min) · `batch` (2 g) · `long` (14 g) ·
  `verylong` (illimitata) · `dii-corsi`.
- Job GPU: script `.job` + `sbatch`, stato `squeue`, stop `scancel`. Esempio minimo:
  ```bash
  #SBATCH --gres=gpu:1 --partition=batch --mem=96000 --time=120
  source ~/.bashrc && python train.py
  ```
- **Il download NON usa SLURM** (è I/O + attesa coda, non GPU): gira sul login node in `nohup`.

---

## 5. Credenziali CDS (per i download)

Il download legge `~/.cdsapirc` (formato `url:` + `key:`, permessi `600`). API key personale
Copernicus CDS. Il login node ha internet in uscita (verificato: HTTP 200 verso il CDS).

---

## Dettaglio dati — perché così

**Cosa.** ERA5-Land **0.1°** giornaliero, `tmax/tmin/tmean`, box `[N 43, W 14, S 40, E 17.5]`
(piana di Foggia + Gargano con margine; si sottocampiona per i label), **1950–2024**. Volume
~0.4 GB: il dato è piccolo, il collo di bottiglia è la **coda CDS**.

**Perché 75 anni.** Come nel run Po: servono per intervalli di confidenza stretti e per la
robustezza tra epoche. La finestra di test lunga è ciò che stringe i CI.

**Perché 225 richieste a blocchi.** 1 richiesta per **(anno, statistica)**: il CDS ha un tetto
di costo (1 anno orario ≈ 52k campi, già al limite → niente multi-anno) e accetta **una
statistica per richiesta** (75 × 3 = 225). Girano **in sequenza** (mai in parallelo) e sono
**resumabili**.

**Stream 2 (dopo).** Z500 (geopotenziale 500 hPa) su box sinottico più largo, da ERA5
pressure-levels: è il predittore *causale* del blocco anticiclonico. Parte dopo le temperature.
