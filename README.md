# Machine Learning for Vibration-Based Structural Change Detection and Localisation

COM S 5730 Machine Learning · Group 1

The project compares five classifiers on four-channel cantilever-beam vibration recordings. Detection distinguishes reference recordings from added-mass configurations. Localisation predicts which of the five measured positions holds the mass, given a changed record.

## Run the project

Use Python 3.11 or 3.12 and run the commands from the project root. The official ZIP belongs at `data/raw/cantilever_beam.zip` and can be read directly. To use another ZIP path or an extracted dataset, pass `--raw PATH`. [Official archive](https://data.uni-hannover.de/en/dataset/cantilever-beam-dataset-for-structural-change-localisation/resource/6350fc21-2dfd-4067-ac02-db118348c996)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_project.py
```

On Windows, this project's long directory path can exceed the path limit during dependency installation. Use a short virtual environment path and call its Python directly.

```powershell
$projectEnv = Join-Path $env:TEMP 'coms5730-ml'
python -m venv $projectEnv
$projectPython = Join-Path $projectEnv 'Scripts\python.exe'
& $projectPython -m pip install -r requirements.txt
& $projectPython run_project.py
```

The default command inventories the data, builds features, trains and evaluates the models, and generates the proposal ablations and classroom-technique comparisons. Stages are also available from the same entry point.

```sh
python run_project.py inventory
python run_project.py features
python run_project.py evaluate
python run_project.py ablations
python run_project.py techniques
python run_project.py summary
```

The seed is 5730 in `config.json`. Training uses one numerical thread. `results/run_info.json` records the configuration, software versions and input fingerprints from a full run. Use `--results PATH` and `--data-dir PATH` to give a separate run its own output directories.

## Verified dataset

The archived release contains 37 raw recordings and 35 distinct mass–position configurations. Three independent recordings share the no-mass reference configuration, one for each measurement day. The 34 changed recordings cover five positions (40, 60, 80, 100 and 120 cm) and eight masses (1, 2.5, 5, 10, 15, 20, 25 and 50 g). All five positions are present at six masses. The 15 g and 20 g configurations occur at 40 and 60 cm. Filename labels agree with the official modal table. [Dataset audit](data/DATA_PREPARATION.md) · [Official README](https://data.uni-hannover.de/de/dataset/39b91d0b-5b0d-4fb8-bdd9-28c4d942165c/resource/7d957d42-8384-4737-85dc-8b35bc1e025b/download/readme_masslocalisation.pdf)

The MATLAB level-5 measurement files have a `Dat` struct. `Dat.Data` stores samples by channel in units of `g`. The archived order is Acc4, Acc3, Acc2, Acc1. The reader uses `Dat.ChannelNames` to order the four channels by physical position. `Dat.Fs` is approximately 600 Hz. The three reference files are independent groups, including the 637.255 s Day 3 file.

## Signal processing

- Form contiguous, non-overlapping 30 s windows within each file. Discard incomplete tails and log each complete window's quality decision. The default rule excludes non-finite windows and windows with a mean-centred absolute peak over 5 g.
- Extract time-domain moments, RMS and peak statistics and pairwise channel correlations and RMS ratios. Keep the raw window mean and calculate amplitude and spectral features after mean removal.
- Use Hann Welch estimates with 10 s segments and 50% segment overlap. Extract PSD peaks, spectral centroid, bandwidth, entropy and power across five bands between 0.5 and 150 Hz.
- Use frequency-domain decomposition of the four-channel cross-spectral matrix. Within the fixed modal bands, extract the leading spectral peak frequency, the leading eigenvalue's share of spectral energy, and the magnitude of each component of its unit eigenvector. The wide bands correspond to the three resonance regions identified by the dataset authors. The published modal arrays provide an audit of the labels and the resonance regions. Each prediction uses modal features computed from its own raw window.

## Experiments

| Protocol | Train, validation and test unit | Test question |
| --- | --- | --- |
| Known range | Three rotating outer blocks of entire recordings. Each test mass is present in training, and all five locations occur in every split. | How well do the classifiers handle new recordings within the observed range of mass values and location classes? |
| Unseen mass | Eight outer folds. Each holds out one mass entirely for testing and a different mass with complete position coverage for validation. | How well do the classifiers handle a mass value excluded from model fitting and selection? |

Each changed mass–position combination has a single independent recording. A test of a **previously seen exact changed configuration on a new replicate** requires additional independent measurements. Both implemented protocols predict the five known location classes. For detection, each fold uses one reference recording per partition. A fold's test reference is independent of that fold's training and validation references. Across unseen-mass folds, the same reference can recur. The mass and measurement day are associated in this dataset.

The five models are Logistic Regression, RBF SVM, Random Forest, histogram Gradient Boosting, and a shallow MLP. All models use the same partitions and validation search budget. Median imputation and model-specific standardisation are fitted on the data supplied to each fit. Training weights equalise classes and compensate for unequal window counts across recordings. The three candidate parameter settings for each model are compared by validation recording macro-F1, with the first candidate chosen on a tie. The selected model is refitted on train plus validation and evaluated on the test partition. The recorded splits supply all validation data.

Window votes are aggregated into one prediction per recording within each fold. A tie goes to the smallest class label. The recording-level scores are primary. Both levels report Accuracy, macro-Precision, macro-Recall, Macro-F1 and Balanced Accuracy. Detection also reports the recall of each class and precision for the changed class. The pooled confusion matrices use the full task class list. Fold-level macro metrics for 15 g and 20 g localisation average the two positions observed at that mass.

The proposal ablations use the known-range training assignments and fixed settings. They compare feature groups, sensor availability, training-recording count and model complexity. The sensor experiment tests all 15 nonempty subsets of the four channels with the same time/spectral representation and Logistic Regression. A learning-curve repeat takes increasing nested subsets of training recordings.

## Classroom technique comparisons

Run `python run_project.py techniques` to repeat these comparisons from the feature CSV. They use the original outer test assignments. In each outer fold, the remaining recordings form the development set for two complementary inner folds. Known-range folds group by recording and setup. Unseen-mass folds place every changed recording at a given mass in the same inner block. Each inner block contains one reference recording and all five location classes.

| Comparison | Settings |
| --- | --- |
| Fixed settings and tuned models | All five families, with a parameter grid over Logistic Regression `C`, SVM `C` and RBF `gamma` plus a linear kernel, Random Forest tree count, depth and leaf size, histogram Gradient Boosting learning rate, boosting rounds and depth, and MLP width and regularisation |
| Signal representation | Time, Welch spectral, modal, time plus Welch, and all predictors with fixed Logistic Regression and RBF SVM settings |
| Standardisation | Original feature scales and training-fitted standardisation with Logistic Regression and RBF SVM. The Logistic Regression comparison uses Newton–Cholesky in both arms to fit the same objective reliably across scales |
| PCA | All predictors and 90%, 95%, 99% variance thresholds, including the threshold selected by inner CV with the full feature set also eligible |
| ANOVA feature screening | All predictors and the top 5, 10, 20, 30, 50 or 100 features, with inner CV also choosing among those options. Each screening fit ranks features on the training recordings' medians |
| Class balance | Recording weights alone and the same weights adjusted to give each class equal total weight, with all five model families |

The grid search pools recording predictions from the two inner validation folds and ranks candidates by macro-F1. Ties favour the first candidate, starting with the fixed settings or the full feature set. Each selected configuration is refitted on the full development set before outer testing. The imputer, scaler, PCA and ANOVA screening run inside the model pipeline. The scaler uses the same recording weights in the two class-balance conditions. MLP uses the L-BFGS solver, so its grid varies width and the L2 penalty. Recording-level paired deltas report each variant's score minus its stated control. [Technique metrics](results/techniques/tables/metrics.csv) · [Inner split audit](results/techniques/tables/inner_cv_manifest.csv)

## Results and files

| File or directory | Contents |
| --- | --- |
| [data/metadata.csv](data/metadata.csv) | Source member paths, labels, channel and rate checks, lengths and signal hashes |
| [data/interim/](data/interim/) | Dataset and modal inventories and window quality decisions |
| [data/processed/features.csv](data/processed/features.csv) | Window identifiers, labels and waveform-derived predictors |
| [results/tables/model_metrics.csv](results/tables/model_metrics.csv) | Pooled metrics for both protocols, levels and tasks |
| [results/tables/split_manifest.csv](results/tables/split_manifest.csv) | Train, validation and test assignment of every recording by fold |
| [results/tables/](results/tables/) | Fold scores, hyperparameter trials, selected models, predictions, confusion counts and ablations |
| [results/figures/](results/figures/) | Model comparison, confusion matrices, mass generalisation, dataset design and ablation figures |
| [results/tables/sensor_count_results.csv](results/tables/sensor_count_results.csv) | Mean and range of sensor-subset scores at each sensor count |
| [results/techniques/tables/](results/techniques/tables/) | Paired scores, inner CV trials, held-out votes, confusion counts and feature-selection frequency |
| [results/techniques/figures/](results/techniques/figures/) | Tuning, time and frequency fusion, standardisation, PCA, ANOVA and class-balance comparisons |
| [results/PROJECT_SUMMARY.md](results/PROJECT_SUMMARY.md) | Report-ready tables of recording-level test scores |
| [report/RESULTS_ANALYSIS.md](report/RESULTS_ANALYSIS.md) | Interpretation and experimental limitations |

## Data citation

Ragnitz, J., Jonscher, C., Hofmeister, B., Warnken, S., and Rolfes, R. (2026). *Cantilever Beam Dataset for Structural Change Localisation*. LUIS, Leibniz University Hannover. CC BY 4.0. [DOI 10.25835/dr0bu9oq](https://doi.org/10.25835/dr0bu9oq)

## License

The project's original software is available under the [MIT License](LICENSE). The Hannover measurements and database are credited to Ragnitz and colleagues under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included data tables adapt their release by normalising recording labels, auditing the files and extracting features. Download the raw archive from the official source to reproduce the full pipeline. [Hannover data repository](https://doi.org/10.25835/dr0bu9oq)
