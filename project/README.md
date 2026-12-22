# Progetto sEMG · ParkinSenseDB

Classificazione per soggetto PD/control da otto canali sEMG a 1.000 Hz. Il loader riproduce il preprocessing A2 sulle registrazioni originali e produce finestre di 2 s con 50% di overlap.

## File del progetto

| Cosa consultare | File |
| --- | --- |
| Percorso di lavoro, tabelle e grafico | [Notebook eseguito](progetto.ipynb) |
| Impostazioni del dataset e partizioni per soggetto | [Configurazione sEMG](../src/iomtlab/config.py), [partizioni.py](partizioni.py) |
| Lettura del CSV, filtraggio, finestre e feature | [loader.py](loader.py), [dati_semg.py](dati_semg.py), [feature_semg.py](feature_semg.py) |
| Addestramento di RF48 e C3, test e LOSO | [models.py](models.py), [valutazione_semg.py](valutazione_semg.py) |
| Metriche aggregate degli esperimenti | [risultati_riferimento.json](risultati_riferimento.json) |

## Dati e avvio locale

Il codice di consegna si trova sul ramo [`codex/consegna-semg`](https://github.com/BartDn/iomt-labs-students/tree/codex/consegna-semg) del fork.

Usare la copia di `entire_dataset_raw.csv` fornita per il progetto, derivata da [ParkinSenseDB v2](https://data.mendeley.com/datasets/brpx8jwsh7/2) (CC BY 4.0 per il dataset pubblico). Il loader cerca il CSV in `data/parkinsense/`.

Dalla radice del repository, creare l'ambiente con Python 3.12 e installare le versioni delle librerie usate per la verifica. Nella stessa sessione PowerShell, `$python` indica l'interprete da usare per tutti i comandi successivi.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
& $python -m pip install -e ".[dev]" "numpy==2.5.5" "pandas==3.0.1" "scipy==1.18.1" "scikit-learn==1.9.1" "matplotlib==3.11.2"
```

Se il CSV è in un'altra cartella, impostare `IOMTLAB_DATA_DIR` sulla cartella che lo contiene. Sostituire il percorso qui sotto con quello effettivo.

```powershell
$env:IOMTLAB_DATA_DIR = (Resolve-Path 'C:\percorso\dati-semg').Path
```

Si può aprire il notebook con `& $python -m jupyterlab project/progetto.ipynb`.

La fase dati salva `work/windows.npz` nel formato del corso, `work/window_metadata.csv` con le chiavi delle finestre e `work/rf48_features.npz` con le feature RF48. I sorgenti dei parametri sono in `src/iomtlab/config.py`. Il CSV, i metadati generati e le cache restano nei percorsi esclusi da Git.

## Riproduzione delle valutazioni

Le celle ricostruiscono i dati quando mancano le cache e, per impostazione iniziale, mostrano le metriche già salvate. Per rifare gli addestramenti dal notebook, impostare `RIADDESTRA_RF48` e/o `RIADDESTRA_C3` a `True`. La riproduzione usa il seed 42, gli stessi gruppi di soggetti e il medesimo ordine delle finestre dei fit originali.

Per ricalcolare i risultati del test sugli 11 soggetti, usare il protocollo `holdout`. Il primo comando prepara anche i dati se la cartella `work/` è vuota.

```powershell
& $python project/valutazione_semg.py --modello RF48 --protocollo holdout
& $python project/valutazione_semg.py --modello C3 --protocollo holdout
```

Per ripetere anche le due LOSO di ciascun modello si usa il protocollo `loso`.

```powershell
& $python project/valutazione_semg.py --modello RF48 --protocollo loso
& $python project/valutazione_semg.py --modello C3 --protocollo loso
```

I programmi stampano le metriche e le salvano in `work/riproduzione_semg/`. In tutti i casi il numero di soggetti corretti è `soggetti_corretti` e il macro-F1 per finestra è `macro_f1`.

| Valutazione | Soggetti RF48 | Macro-F1 finestre RF48 | Soggetti C3 | Macro-F1 finestre C3 |
| --- | ---: | ---: | ---: | ---: |
| Test 42/11 | 8/11 | 0,7320 | 10/11 | 0,7782 |
| LOSO sui 53 soggetti | 47/53 | 0,7526 | 45/53 | 0,7573 |
| LOSO sui 52 soggetti senza ID29 | 46/52 | 0,7601 | 47/52 | 0,7888 |

Con `--protocollo loso --id 29` si ripete la sola fold di ID29. Con il protocollo LOSO completo si fanno 53 + 52 fit per modello. Ogni fold conclusa è salvata in `work/riproduzione_semg/` e viene riutilizzata se dati e configurazione del fit coincidono. A inizio sessione C3 crea una cache locale in formato channels-first (circa 1,3 GiB). La verifica è stata eseguita con Python 3.12.14 su CPU. Gli score della CNN possono variare tra piattaforme e build di PyTorch anche a parità di seed.

## Prove di corrispondenza e perimetro

- 21.712 finestre A2 da 748 acquisizioni riprodotte campione per campione e 1.042.176 valori di feature RF48 identici agli ingressi originali. I soggetti dello split 31/11/11 coincidono con quelli degli esperimenti.
- Funzioni di fit e metriche portate dalle campagne precedenti. [Risultati aggregati di riferimento](risultati_riferimento.json) con indicazione della provenienza. Il notebook indica quali tabelle provengono da una replica locale completa e quali dalla campagna originale.
- Verifica della replica: 105 fold RF48, test 42/11 per RF48 e C3, e fold C3 per ID29 nella LOSO53. Tutte le decisioni e le metriche verificate coincidono con le originali. Il ramo C3 usa quattro thread CPU per il test storico e due per le LOSO, come nelle esecuzioni del progetto. Le tabelle complete LOSO di C3 provengono dalla campagna originale.
- Esito di `check_fork()` sul progetto: quattro controlli su cinque superati. Il controllo dei due template di rete della letteratura resta aperto. La fase di implementazione e verifica su nodo è fuori dal perimetro del progetto.
