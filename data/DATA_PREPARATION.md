# Hannover dataset audit

The project uses the official `cantilever_beam.zip`. The inspected ZIP has 41 files, a length of 108,405,540 bytes and SHA-256 `f2972e979b8b168846a3107ccb65bcf45406f99212e936433f2a99756479a0e0`. The pipeline reads it in place. [Official archive](https://data.uni-hannover.de/en/dataset/cantilever-beam-dataset-for-structural-change-localisation/resource/6350fc21-2dfd-4067-ac02-db118348c996)

## File structure and measurements

| Archive component | Contents |
| --- | --- |
| `Data/RawData_DatFormat/*.MAT` | 37 MATLAB level-5 files with `Dat.Fs`, `Dat.Time`, `Dat.Data`, `Dat.ChannelNames` and `Dat.ChannelUnits` |
| `Data/ModalProperties/LiveBeamModalData.mat` | 1,655 rows of modal analysis and reference data with 35 distinct `mfMassCase` pairs |
| `Data/BeamData/LiveBeamData.mat` and two `.m` files | Finite-element model inputs and scripts |

The acceleration matrices have four columns of double-precision values in `g`. All files have `Dat.Fs = 599.9999715015306` Hz and MATLAB `datetime` metadata in `Dat.Time`. Relative window times come from sample offsets and the stored frequency. Thirty-six recordings span 302.220 s to 355.652 s. The Day 3 reference spans 637.255 s and stays intact as one split group.

| Sensor name | Raw column (one-based) | Position along beam (cm) |
| --- | ---: | ---: |
| Acc1 | 4 | 50 |
| Acc2 | 3 | 72 |
| Acc3 | 2 | 94 |
| Acc4 | 1 | 116 |

## Recording labels

The raw names identify position, mass, day and nominal rate. Decimal commas indicate fractional grams. `60cm_2,5_Day3_600Hz.MAT` lacks the `g` suffix and matches the 60 cm, 2.5 g pair in `mfMassCase`. The three files beginning `0cm_0g` are the unloaded reference recordings. Day 1, 2 and 3 have 11, 12 and 14 recordings respectively.

The published description lists 35 states and six mass magnitudes. The archive also contains the 15 g and 20 g measurements at 40 and 60 cm. The 35 unique archived configurations consist of 34 changed setups and the reference setup, with three date-specific reference files. All labels used for fitting come from the verified raw-recording manifest. [Official README](https://data.uni-hannover.de/de/dataset/39b91d0b-5b0d-4fb8-bdd9-28c4d942165c/resource/7d957d42-8384-4737-85dc-8b35bc1e025b/download/readme_masslocalisation.pdf)

## Official modal measurements

The four frequency and frequency-standard-deviation arrays each have shape 1,655 × 3. The accompanying MATLAB localisation script identifies those columns as modes 2, 3 and 4. The modal file also contains `mfMassCase` with shape 1,655 × 2. Analysis rows repeat within a setup with different reference rows. The fields give the configuration but contain no day or start time for joining those rows to individual raw windows. The pipeline records explained duplication in `data/interim/modal_inventory.csv` and estimates its model inputs directly from the acceleration windows.

## Regenerate the audit

```sh
python run_project.py inventory
```

The inventory regenerates `metadata.csv`, `interim/dataset_inventory.json`, `interim/modal_inventory.csv` and `interim/window_quality.csv`. The quality ledger identifies the first 30 s window of `80cm_10g_Day1_600Hz.MAT` as above the 5 g peak rule. That file's remaining windows are available for modelling.
