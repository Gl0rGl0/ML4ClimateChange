# docs — Documentazione, Paper & Runbook

## Purpose

Raccolta della documentazione tecnica, scientifica e operativa del progetto: paper accademico LaTeX, slide di presentazione, runbook per il cluster e guide metodologiche.

## Ownership

- `docs/paper/` — sorgente LaTeX del paper (`paper_heatwave_capitanata.tex`), presentazione Beamer (`presentazione_heatwave_capitanata.tex`), note di verifica numerica (`NOTA_VERIFICA_NUMERI.md`) e glossario della presentazione (`GLOSSARIO_PRESENTAZIONE.md`)
- `docs/runbooks/` — procedure operative per cluster SLURM, runbook di validazione e review metodologiche
- `docs/tutorials/` — notebook e tutorial per onboarding ed esplorazione interattiva

## Local Contracts

- **Integrità dei Numeri:** I valori numerici riportati nel paper e nelle presentazioni devono provenire esclusivamente dagli snapshot canonici in `results/` (es. `results/capitanata_full_tuning_20260824_103fbaf/`) o dalle verifiche formalizzate in `NOTA_VERIFICA_NUMERI.md`.
- **Dichiarazione Protocollo:** Distinguere chiaramente nei testi tra i risultati storici preliminari (es. bacino del Po) e il benchmark finale omogeneo della Capitanata.

## Work Guidance

- Durante l'aggiornamento dei file `.tex`, verificare che label, tabelle e figure puntino ad artefatti effettivamente presenti in `results/figures/` o `results/`.
- Mantenere i runbook sincronizzati con gli script in `scripts/slurm/`.

## Verification

- Verifica coerenza numerica rispetto a `docs/paper/NOTA_VERIFICA_NUMERI.md` e `RESULTS.md`.

## Child DOX Index

*(Nessun child DOX).*
