import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, fbeta_score, precision_recall_curve,
                             roc_curve, roc_auc_score, average_precision_score,
                             brier_score_loss)

RESULTS_DIR = "./results/early_warning" if os.path.exists("./results/early_warning") else "./results_early_warning"
IMAGES_DIR = "./results/figures/early_warning"
LABELS = ["verde", "giallo", "arancione", "rosso"]
LEAD = 3

def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    path = os.path.join(IMAGES_DIR, fig_id + "." + fig_extension)
    print("Saving figure:", fig_id)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)

def main():
    if not os.path.exists(RESULTS_DIR):
        print(f"\n[ERRORE] La cartella '{RESULTS_DIR}' non esiste.")
        print("Assicurati di aver eseguito il training sulla VM ed aver scaricato la cartella dei risultati.")
        sys.exit(1)

    print("Caricamento risultati in corso...")
    try:
        y_test = np.load(f"{RESULTS_DIR}/y_test.npy")
        y_val = np.load(f"{RESULTS_DIR}/y_val.npy")
        
        log_scores = np.load(f"{RESULTS_DIR}/log_scores.npy")
        rf_scores = np.load(f"{RESULTS_DIR}/rf_scores.npy")
        svm_scores = np.load(f"{RESULTS_DIR}/svm_scores.npy")
        lstm_scores = np.load(f"{RESULTS_DIR}/lstm_scores.npy")
        
        log_pred = np.load(f"{RESULTS_DIR}/log_pred.npy")
        rf_pred = np.load(f"{RESULTS_DIR}/rf_pred.npy")
        svm_pred = np.load(f"{RESULTS_DIR}/svm_pred.npy")
        lstm_pred = np.load(f"{RESULTS_DIR}/lstm_pred.npy")
        
        op_scores_test = np.load(f"{RESULTS_DIR}/op_scores_test.npy")
        val_scores = np.load(f"{RESULTS_DIR}/val_scores.npy")
        
        t_test = np.load(f"{RESULTS_DIR}/t_test.npy")
        c_test = np.load(f"{RESULTS_DIR}/c_test.npy")
        t_val = np.load(f"{RESULTS_DIR}/t_val.npy")
        c_val = np.load(f"{RESULTS_DIR}/c_val.npy")
        
        lats = np.load(f"{RESULTS_DIR}/lats.npy")
        lons = np.load(f"{RESULTS_DIR}/lons.npy")
        
        # Load times
        times = np.load(f"{RESULTS_DIR}/times.npy")
        times = pd.to_datetime(times)
        
        # Raw vars for EDA
        tmax = np.load(f"{RESULTS_DIR}/tmax.npy")
        tmin = np.load(f"{RESULTS_DIR}/tmin.npy")
        tmean = np.load(f"{RESULTS_DIR}/tmean.npy")
        precipitation = np.load(f"{RESULTS_DIR}/precipitation.npy")
        have_dew = os.path.exists(f"{RESULTS_DIR}/dewpoint.npy")
        if have_dew:
            dewpoint = np.load(f"{RESULTS_DIR}/dewpoint.npy")
        have_msl = os.path.exists(f"{RESULTS_DIR}/msl.npy")
        if have_msl:
            msl = np.load(f"{RESULTS_DIR}/msl.npy")
        have_tcc = os.path.exists(f"{RESULTS_DIR}/tcc.npy")
        if have_tcc:
            tcc = np.load(f"{RESULTS_DIR}/tcc.npy")
            
        heatwave = np.load(f"{RESULTS_DIR}/heatwave.npy")
        threshold = np.load(f"{RESULTS_DIR}/threshold.npy")
        
        imp_by_feature = np.load(f"{RESULTS_DIR}/imp_by_feature.npy")
        imp_by_day = np.load(f"{RESULTS_DIR}/imp_by_day.npy")
        
        leads = np.load(f"{RESULTS_DIR}/leads.npy")
        model_f1_lead = np.load(f"{RESULTS_DIR}/model_f1_lead.npy")
        persist_f1_lead = np.load(f"{RESULTS_DIR}/persist_f1_lead.npy")
        
        with open(f"{RESULTS_DIR}/op_name.txt", "r") as f:
            op_name = f.read().strip()
            
    except FileNotFoundError as e:
        print(f"\n[ERRORE] File mancante in '{RESULTS_DIR}': {e.filename}")
        print("Assicurati di aver scaricato tutti i file numpy dalla VM.")
        sys.exit(1)

    n_times, n_cells = tmax.shape
    n_samples_test = len(y_test)
    print("Risultati caricati con successo!")
    print(f" - Campioni test set: {n_samples_test}")
    print(f" - Griglia geografica: {len(lats)}x{len(lons)} ({n_cells} celle)")
    print(f" - Modello operativo selezionato: {op_name}")

    # ==========================================
    # 1. ANALISI ESPLORATIVA (EDA) LOCALE
    # ==========================================
    print("\nGenerazione grafici EDA...")
    years = times.year.values
    months = times.month.values
    
    # Rilevamento degli split cronologici (train/val/test) dai file caricati
    split_train = int(t_val.min()) if len(t_val) else int(n_times * 0.5)
    split_val = int(t_test.min())
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # (a) Distribuzione tmax
    ax = axes[0, 0]
    ax.hist(tmax[:split_train].ravel(), bins=50, density=True, alpha=0.6, label="train")
    ax.hist(tmax[split_val:].ravel(),   bins=50, density=True, alpha=0.6, label="test")
    ax.axvline(threshold.mean(), color="k", ls="--", lw=1.5, label="P90 media (train)")
    ax.set_title("Distribuzione tmax"); ax.set_xlabel("tmax (°C)"); ax.set_ylabel("densità")
    ax.legend()

    # (b) Ciclo stagionale
    ax = axes[0, 1]
    tmax_daily = tmax.mean(axis=1)
    mm = pd.Series(tmax_daily, index=months).groupby(level=0).agg(["mean", "min", "max"])
    ax.plot(mm.index, mm["mean"], "o-", color="C3", label="media")
    ax.fill_between(mm.index, mm["min"], mm["max"], alpha=0.2, color="C3", label="min-max")
    ax.set_title("Ciclo stagionale tmax"); ax.set_xlabel("mese"); ax.set_ylabel("tmax (°C)")
    ax.set_xticks(range(1, 13)); ax.legend()

    # (c) Prevalenza canicole per mese
    ax = axes[1, 0]
    hw_daily = heatwave.mean(axis=1)
    prev_month = pd.Series(hw_daily, index=months).groupby(level=0).mean()
    ax.bar(prev_month.index, prev_month.values, color="C1")
    ax.set_title("Prevalenza canicole per mese")
    ax.set_xlabel("mese"); ax.set_ylabel("frazione giorni-cella"); ax.set_xticks(range(1, 13))

    # (d) Giorni di canicola per anno
    ax = axes[1, 1]
    hw_year = pd.Series(heatwave.sum(axis=1) / n_cells, index=years).groupby(level=0).sum()
    ax.bar(hw_year.index.astype(str), hw_year.values, color="C2")
    ax.set_title("Giorni di canicola per anno (media celle)")
    ax.set_xlabel("anno"); ax.set_ylabel("giorni")

    save_fig("eda_overview")
    plt.close()

    # Mappa delle correlazioni
    feat_dict = {
        "temperature": tmax.ravel(),  # tmax contiene la temperatura media nei nuovi dati
        "precipitation": precipitation.ravel()
    }
    if have_dew:
        feat_dict["dewpoint"] = dewpoint.ravel()
    if have_msl:
        feat_dict["msl"] = msl.ravel()
    if have_tcc:
        feat_dict["tcc"] = tcc.ravel()
        
    feat_df = pd.DataFrame(feat_dict)
    corr = feat_df.corr()
    
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, "%.2f" % corr.iloc[i, j], ha="center", va="center", fontsize=10)
    ax.set_title("Correlazione feature grezze"); fig.colorbar(im, ax=ax)
    save_fig("eda_correlation")
    plt.close()

    # ==========================================
    # 2. CONFRONTO PERFORMANCE SUL TEST SET (SOGLIA DEFAULT 0.5)
    # ==========================================
    test_years_all = times[t_test]
    min_test_yr = test_years_all.year.min()
    max_test_yr = test_years_all.year.max()
    print("\n" + "=" * 60)
    print(f"=== CONFRONTO MODELLI SUL TEST {min_test_yr}-{max_test_yr} (SOGLIA 0.5) ===")
    print("=" * 60)
    print("  %-13s  P      R      F1     ROC-AUC" % "modello")
    
    def calculate_metrics(y_true, y_pred, scores):
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, scores)
        return p, r, f, auc

    for name, pred, scores in [
        ("LogReg", log_pred, log_scores),
        ("RandomForest", rf_pred, rf_scores),
        ("SVM", svm_pred, svm_scores),
        ("LSTM", lstm_pred, lstm_scores)
    ]:
        p, r, f, auc = calculate_metrics(y_test, pred, scores)
        print("  %-13s %.3f  %.3f  %.3f  %.3f" % (name, p, r, f, auc))

    # ==========================================
    # 3. FEATURE IMPORTANCE (RANDOM FOREST)
    # ==========================================
    print("\nGenerazione grafico importanza feature...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    FEAT_NAMES = ["tmax", "tmin", "tmean", "trange", "tmax_anom", "tmean_anom", "margin"]
    if have_dew:
        FEAT_NAMES.append("humidity")
    # Z500
    if len(imp_by_feature) == len(FEAT_NAMES) + 3: # with z500
        FEAT_NAMES.append("z500_anom")
    all_feat_names = FEAT_NAMES + ["sin_day", "cos_day"]
    
    order = np.argsort(imp_by_feature)
    
    # (a) per feature
    ax = axes[0]
    ax.barh([all_feat_names[i] for i in order], imp_by_feature[order], color="C0")
    ax.set_title("Importanza per feature (somma sui 7 giorni)")
    ax.set_xlabel("importanza")

    # (b) per giorno della finestra
    ax = axes[1]
    day_labels = ["t-%d" % (7 - 1 - d) for d in range(7)]
    ax.bar(day_labels, imp_by_day, color="C3")
    ax.set_title("Importanza per giorno della finestra")
    ax.set_xlabel("giorno (t-0 = ultimo osservato)"); ax.set_ylabel("importanza")
    
    save_fig("feature_importance")
    plt.close()

    # ==========================================
    # 4. TUNING SOGLIA OPERATIVA (F0.5) SU VALIDATION
    # ==========================================
    prec_v, rec_v, thr_v = precision_recall_curve(y_val, val_scores)
    beta = 0.5
    f_beta = (1 + beta**2) * prec_v[:-1] * rec_v[:-1] / (beta**2 * prec_v[:-1] + rec_v[:-1] + 1e-9)
    best = int(np.nanargmax(f_beta))
    operating_threshold = float(thr_v[best])
    
    print("\n" + "=" * 60)
    print("=== TUNING SOGLIA OPERATIVA (METRICA F0.5) ===")
    print("=" * 60)
    print(f"Soglia operativa calibrata (massimizza F0.5 su Validation): {operating_threshold:.3f}")
    print(f"  - (Validation) Precision: {prec_v[best]:.3f} | Recall: {rec_v[best]:.3f}")

    y_pred_def = (op_scores_test >= 0.5).astype(int)
    y_pred_op = (op_scores_test >= operating_threshold).astype(int)

    p_def, r_def, f_def, auc_def = calculate_metrics(y_test, y_pred_def, op_scores_test)
    p_op, r_op, f_op, auc_op = calculate_metrics(y_test, y_pred_op, op_scores_test)
    f05_op = fbeta_score(y_test, y_pred_op, beta=0.5)

    print(f"\nRisultati sul Test Set ({min_test_yr}-{max_test_yr}) per il modello calibrato '{op_name}':")
    print(f"  - Alla soglia di default (0.5):")
    print(f"      Precision: {p_def:.3f} | Recall: {r_def:.3f} | F1: {f_def:.3f}")
    print(f"  - Alla soglia operativa ({operating_threshold:.3f}):")
    print(f"      Precision: {p_op:.3f} | Recall: {r_op:.3f} | F1: {f_op:.3f} | F0.5: {f05_op:.3f}")

    # Plot Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (title, pred) in zip(axes, [
        ("soglia default (0.5)", y_pred_def),
        ("soglia operativa (max F0.5)", y_pred_op)
    ]):
        cm = confusion_matrix(y_test, pred)
        ax.imshow(cm, cmap="Blues", interpolation="nearest")
        ax.set_title(f"{op_name}\n{title}")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["no canicola", "canicola"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["no canicola", "canicola"])
        # Annotazioni
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black" if cm[i, j] < cm.max()/2 else "white", fontsize=12)
        ax.set_xlabel("Predetto"); ax.set_ylabel("Reale")
    save_fig("confusion_matrices")
    plt.close()

    # ==========================================
    # 5. CURVE DI PRESTAZIONE (ROC & PR CURVES)
    # ==========================================
    print("\nGenerazione curve ROC e Precision-Recall...")
    precisions, recalls, _ = precision_recall_curve(y_test, op_scores_test)
    fpr, tpr, _ = roc_curve(y_test, op_scores_test)

    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, "b-", linewidth=2)
    plt.xlabel("Recall", fontsize=14); plt.ylabel("Precision", fontsize=14)
    plt.axis([0, 1, 0, 1]); plt.grid(True)
    plt.title(f"Curva Precision-Recall ({op_name} Calibrato)")
    save_fig("heatwave_precision_vs_recall")
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, "r-", linewidth=2, label=f"AUC: {auc_op:.3f}")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate', fontsize=14); plt.ylabel('True Positive Rate (Recall)', fontsize=14)
    plt.axis([0, 1, 0, 1]); plt.grid(True); plt.legend()
    plt.title(f"Curva ROC ({op_name} Calibrato)")
    save_fig("heatwave_roc_curve")
    plt.close()

    # ==========================================
    # 6. LIVELLI DI ALLERTA
    # ==========================================
    print("\nCalcolo livelli di allerta...")
    # Soglie allerta
    def thr_for_recall(target):
        ok = rec_v[:-1] >= target
        return float(thr_v[ok].max()) if ok.any() else 0.0

    def thr_for_precision(target):
        ok = prec_v[:-1] >= target
        return float(thr_v[ok].min()) if ok.any() else float(thr_v.max())

    thr_yellow = thr_for_recall(0.95)
    thr_orange = operating_threshold
    thr_red = thr_for_precision(0.95)
    thr_orange = max(thr_orange, thr_yellow)
    thr_red = max(thr_red, thr_orange)

    print(f"Soglie Livelli di Allerta -> Giallo: {thr_yellow:.3f} | Arancione: {thr_orange:.3f} | Rosso: {thr_red:.3f}")

    def alert_level(p):
        lvl = np.zeros(len(p), dtype=int)
        lvl[p >= thr_yellow] = 1
        lvl[p >= thr_orange] = 2
        lvl[p >= thr_red] = 3
        return lvl

    levels = alert_level(op_scores_test)

    print("\nGiorni-cella per livello allerta nel Test (frazione di canicole reali):")
    for k, lab in enumerate(LABELS):
        m = levels == k
        n = int(m.sum())
        frac = float(y_test[m].mean()) if n else 0.0
        print("  %-9s n=%5d  quota canicole reali=%.2f" % (lab, n, frac))

    # ==========================================
    # 7. TIME-SERIES VISUALIZATION (CELLA 0)
    # ==========================================
    print("\nGenerazione grafici temporali per Cella 0...")
    cell = 0
    mask = c_test == cell
    
    times_test = times[split_val:]
    tmax_test = tmax[split_val:, cell]
    heat_actual_test = heatwave[split_val:, cell]
    
    # Allinea indici di predizione
    pred_idx_op = t_test[mask][y_pred_op[mask] == 1]

    plt.figure(figsize=(13, 5))
    plt.plot(times_test, tmax_test, "b-", linewidth=1, label="Tmax giornaliera")
    plt.axhline(threshold[cell], color="k", linestyle="--", linewidth=1, label="Soglia canicola P90 (train)")
    plt.plot(times_test[heat_actual_test], tmax_test[heat_actual_test], "go", markersize=6, label="Canicola Reale")
    plt.plot(times[pred_idx_op], tmax[pred_idx_op, cell], "rx", markersize=9, label=f"Predizione {op_name} (Soglia Operativa)")
    plt.title(f"Rilevamento Ondate di Calore - Test Set (Cella 0, Lat: {lats[0]:.2f}, Lon: {lons[0]:.2f})", fontsize=13)
    plt.ylabel("Temperatura (°C)"); plt.legend(loc="upper left"); plt.grid(True)
    save_fig("heatwave_detection_test")
    plt.close()

    # Timeline livelli di allerta
    order = np.argsort(t_test[mask])
    idx = t_test[mask][order]
    lev = levels[mask][order]
    colors_alert = np.array(["#2ca02c", "#f1c40f", "#e67e22", "#d62728"])

    plt.figure(figsize=(13, 5))
    plt.plot(times_test, tmax_test, "-", color="0.5", linewidth=1, label="Tmax giornaliera")
    plt.axhline(threshold[cell], color="k", linestyle="--", linewidth=1, label="Soglia canicola P90 (train)")
    
    for k, lab in enumerate(LABELS):
        sel = idx[lev == k]
        if len(sel):
            plt.scatter(times[sel], tmax[sel, cell], s=18, color=colors_alert[k], label="allerta " + lab, zorder=3)
            
    real = idx[heatwave[idx, cell]]
    plt.scatter(times[real], tmax[real, cell], s=70, facecolors="none", edgecolors="k", linewidths=1.2, label="canicola reale", zorder=2)
    plt.title("Livelli di allerta ondata di calore - Test Set (Cella 0)", fontsize=13)
    plt.ylabel("Temperatura (°C)"); plt.legend(loc="upper right", ncol=2, fontsize=10); plt.grid(True)
    save_fig("heatwave_alert_levels")
    plt.close()

    # ==========================================
    # 8. CONFRONTO BASELINE E BRIER SKILL SCORE
    # ==========================================
    # Persistenza (+LEAD)
    persist_pred = heatwave[t_test - LEAD, c_test].astype(int)
    
    # Climatologia
    doy_all = times.dayofyear.values
    clim_rate = np.zeros(367)
    hw_tr, doy_tr = heatwave[:split_train], doy_all[:split_train]
    for d in range(1, 367):
        sel = doy_tr == d
        if sel.any():
            clim_rate[d] = hw_tr[sel].mean()
    clim_test = clim_rate[doy_all[t_test]]

    print("\n" + "=" * 60)
    print("=== CONFRONTO CON BASELINE SUL TEST SET (TUTTO L'ANNO) ===")
    print("=" * 60)
    
    def show_baseline_row(name, y_true, y_pred, scores=None):
        f = f1_score(y_true, y_pred, zero_division=0)
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        roc = roc_auc_score(y_true, scores) if scores is not None else 0.0
        pr_auc = average_precision_score(y_true, scores) if scores is not None else 0.0
        print("  %-22s F1=%.3f  P=%.3f  R=%.3f  ROC-AUC=%.3f  PR-AUC=%.3f" % (name, f, p, r, roc, pr_auc))

    show_baseline_row("Modello Operativo", y_test, (op_scores_test >= 0.5).astype(int), op_scores_test)
    show_baseline_row(f"Persistenza (+{LEAD}gg)", y_test, persist_pred, persist_pred.astype(float))
    show_baseline_row("Climatologia", y_test, (clim_test >= 0.5).astype(int), clim_test)
    show_baseline_row("Majority Classifier", y_test, np.zeros_like(y_test))

    # Brier Skill Score
    bss = 1 - brier_score_loss(y_test, op_scores_test) / brier_score_loss(y_test, clim_test)
    print(f"\nBrier Skill Score (BSS) vs Climatologia: {bss:+.3f}  (>0 = migliore della climatologia)")

    # Solo Estate (JJA)
    jja = np.isin(times[t_test].month, [6, 7, 8])
    print(f"\n=== SOLO ESTATE JJA (Prevalenza: {y_test[jja].mean():.2%}) ===")
    show_baseline_row("Modello (JJA)", y_test[jja], (op_scores_test[jja] >= 0.5).astype(int), op_scores_test[jja])
    show_baseline_row("Persistenza JJA", y_test[jja], persist_pred[jja], persist_pred[jja].astype(float))

    # ==========================================
    # 9. SKILL VS LEAD-TIME SWEEP
    # ==========================================
    plt.figure(figsize=(8, 5))
    plt.plot(leads, model_f1_lead, "o-", linewidth=2, label="LogReg (Modello)")
    plt.plot(leads, persist_f1_lead, "s--", linewidth=2, label="Persistenza (Baseline)")
    plt.xlabel("lead time (giorni)"); plt.ylabel(f"F1 (test {min_test_yr}-{max_test_yr})")
    plt.title("Skill vs lead-time: il valore del modello cresce con l'orizzonte")
    plt.legend(); plt.grid(True)
    save_fig("leadtime_sweep")
    plt.close()

    # ==========================================
    # 10. MAPPE SPAZIALI E SLIDER
    # ==========================================
    print("\nGenerazione mappa spaziale radar...")
    test_times = np.unique(t_test)
    alert_cmap = mpl.colors.ListedColormap(["#2ca02c", "#f1c40f", "#e67e22", "#d62728"])
    
    # Trova il giorno di picco con più allerte arancioni/rosse
    peak = int(np.argmax([(levels[t_test == ti] >= 2).sum() for ti in test_times]))

    def plot_alert_map(day_pos):
        ti = int(test_times[day_pos])
        sel = t_test == ti
        cells = c_test[sel]
        order = np.argsort(cells)
        cells = cells[order]
        
        pgrid = op_scores_test[sel][order].reshape(len(lats), len(lons))
        lgrid = levels[sel][order].reshape(len(lats), len(lons))
        tgrid = tmax[ti, cells].reshape(len(lats), len(lons))
        agrid = heatwave[ti, cells].reshape(len(lats), len(lons))

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        m0 = ax[0].pcolormesh(lons, lats, tgrid, cmap="coolwarm", shading="auto")
        ax[0].set_title("Tmax (°C)"); fig.colorbar(m0, ax=ax[0])
        m1 = ax[1].pcolormesh(lons, lats, pgrid, cmap="YlOrRd", vmin=0, vmax=1, shading="auto")
        ax[1].set_title("Prob. canicola"); fig.colorbar(m1, ax=ax[1])
        m2 = ax[2].pcolormesh(lons, lats, lgrid, cmap=alert_cmap, vmin=-0.5, vmax=3.5, shading="auto")
        ax[2].set_title("Livello di allerta")
        cb = fig.colorbar(m2, ax=ax[2], ticks=[0, 1, 2, 3]); cb.ax.set_yticklabels(LABELS)
        
        # Cerchi neri su canicole REALI
        yy, xx = np.where(agrid)
        for a in ax:
            a.set_xlabel("lon"); a.set_ylabel("lat")
            a.scatter(lons[xx], lats[yy], facecolors="none", edgecolors="k", s=130, linewidths=1.5)
            
        fig.suptitle(f"Mappa di Early-Warning Spaziale - Giorno: {times[ti].strftime('%Y-%m-%d')}", y=1.03)
        plt.tight_layout()
        return fig

    # Salva il plot del giorno di picco
    fig_peak = plot_alert_map(peak)
    save_fig("heatwave_alert_map")
    plt.close()

    print("\nVisualizzazione interattiva dei giorni di test...")
    # Slider per ambiente Jupyter
    try:
        from ipywidgets import interact, IntSlider
        interact(lambda day_pos: (plot_alert_map(day_pos), plt.show()),
                 day_pos=IntSlider(min=0, max=len(test_times) - 1, step=1, value=peak,
                                   description="Giorno test:", continuous_update=False))
    except Exception:
        # Fallback a visualizzazione singola del picco in ambiente standard
        print("Modulo 'ipywidgets' non installato o non supportato in questo terminale.")
        print("La mappa statica del giorno di picco è stata salvata correttamente in './images/early_warning/heatwave_alert_map.png'.")

if __name__ == "__main__":
    main()
