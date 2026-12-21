# Progetto sEMG · ParkinSenseDB

Classificazione per soggetto PD/control da otto canali sEMG a 1.000 Hz. Il loader riproduce il preprocessing A2 sulle registrazioni originali e produce finestre di 2 s con 50% di overlap. Il notebook del corso è `project/progetto.ipynb`.

## Dati e avvio locale

Installare il pacchetto del corso dalla radice del repository con `python -m pip install -e ".[dev]"`. Usare la copia di `entire_dataset_raw.csv` fornita per il progetto, derivata da [ParkinSenseDB](https://doi.org/10.17632/brpx8jwsh7.2). Il loader cerca il CSV in `data/parkinsense/`. Per usare il file già disponibile altrove, impostare `IOMTLAB_DATA_DIR` sulla cartella che lo contiene prima di avviare Jupyter. Esempio PowerShell dalla radice di questa copia locale:

```powershell
$env:IOMTLAB_DATA_DIR = (Resolve-Path '..\materiale\progetto_semg').Path
jupyter lab
```

La fase dati salva `work/windows.npz` nel formato del corso, `work/window_metadata.csv` con le chiavi delle finestre e `work/rf48_features.npz` con le feature RF48. I sorgenti dei parametri sono in `src/iomtlab/config.py`. Il CSV, i metadati generati e le cache restano nei percorsi esclusi da Git.

## Riproduzione delle valutazioni

Le celle ricostruiscono i dati quando mancano le cache. Per rifare gli addestramenti dal notebook, impostare `RIADDESTRA_RF48` e/o `RIADDESTRA_C3` a `True`. La riproduzione usa il seed 42, gli stessi gruppi di soggetti e il medesimo ordine delle finestre dei fit originali. Dal terminale, aperto nella radice di questa copia, si possono lanciare anche singoli protocolli:

```powershell
python project/valutazione_semg.py --modello RF48 --protocollo holdout
python project/valutazione_semg.py --modello RF48 --protocollo loso
python project/valutazione_semg.py --modello C3 --protocollo holdout
python project/valutazione_semg.py --modello C3 --protocollo loso
```

Con `--protocollo loso --id 29` si ripete la sola fold di ID29. Con il protocollo LOSO completo si fanno 53 + 52 fit per modello. Ogni fold conclusa è salvata in `work/riproduzione_semg/` e viene riutilizzata se dati e configurazione del fit coincidono. A inizio sessione C3 crea una cache locale in formato channels-first (circa 1,3 GiB). L’ambiente di verifica è Python 3.12.14, NumPy 2.5.5, pandas 3.0.1, SciPy 1.18.1, scikit-learn 1.9.1 e PyTorch 2.15.0+cpu.

## Prove di corrispondenza e perimetro

- 21.712 finestre A2 da 748 acquisizioni riprodotte campione per campione e 1.042.176 valori di feature RF48 identici agli ingressi originali. I soggetti dello split 31/11/11 coincidono con quelli degli esperimenti.
- Funzioni di fit e metriche portate dalle campagne precedenti. [Risultati aggregati di riferimento](risultati_riferimento.json) con indicazione della provenienza. Il notebook indica quali tabelle provengono da una replica locale completa e quali dalla campagna originale.
- Verifica della replica: 105 fold RF48, test 42/11 per RF48 e C3, e fold C3 per ID29 nella LOSO53. Tutte le decisioni e le metriche verificate coincidono con le originali. Il ramo C3 usa quattro thread CPU per il test storico e due per le LOSO, come nelle esecuzioni del progetto. Le tabelle complete LOSO di C3 provengono dalla campagna originale.
- La verifica ufficiale `check_fork()` espone anche il controllo dei due template di rete della letteratura. Questo requisito del tutorial generale e la griglia del corso restano da allineare con la docente. La fase di implementazione e verifica su nodo è fuori dal perimetro concordato.
