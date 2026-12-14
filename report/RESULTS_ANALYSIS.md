# Structural change detection and localisation

COM S 5730 Machine Learning · Group 1

## Dataset and evaluation

The official Hannover archive contains 37 independently grouped measurement files. Three are reference measurements, and 34 contain added mass. After applying the fixed quality rule, 387 non-overlapping 30 s windows provided 122 time, spectral and modal predictors. One transient window from the 80 cm, 10 g recording was excluded. The unit of the main evaluation is one majority vote per test recording within a fold. [Dataset audit](../data/DATA_PREPARATION.md)

The known-range protocol tests held-out mass–position combinations with masses and location classes represented in training. In the unseen-mass protocol, a complete mass magnitude is held out in each test fold, with a different magnitude held out for validation. Both tasks use identical recording assignments across all five models. Localisation scores are conditional on a recording containing an added mass. [Split manifest](../results/tables/split_manifest.csv)

## Detection

Logistic Regression and RBF SVM tied for the highest known-range recording macro-F1, at **0.557** with **81.1%** accuracy. Both correctly recognised one of the three reference recordings and 29 of the 34 changed recordings. As a prevalence benchmark, predicting “changed” for every record yields 91.9% accuracy and 0.479 macro-F1. Gradient Boosting reached 89.2% accuracy but classified all three references as changed. This makes reference recall essential to interpreting accuracy on this dataset. [Detection confusion matrices](../results/figures/confusion_detection_known_range.png)

Under unseen mass, Logistic Regression had the highest pooled detection macro-F1, **0.659**, and reached **85.7%** accuracy. It detected all 34 changed recordings and correctly classified two of eight reference test appearances. The eight appearances come from just three independent recordings, with the reference matched to the most represented measurement day for each held-out mass. The result therefore gives limited evidence about performance on new reference measurements. [Unseen-mass detection confusion matrices](../results/figures/confusion_detection_unseen_mass.png)

## Localisation

In the known-range evaluation, Logistic Regression achieved the highest observed recording macro-F1, **0.747**, with **73.5%** accuracy. Gradient Boosting achieved the same accuracy and a macro-F1 of **0.743**. Six of the nine Logistic Regression errors were off by one neighbouring position (20 cm). The remaining errors were off by 40 cm. Every error occurred at 5 g or below. [Known-range localisation confusion matrices](../results/figures/confusion_localisation_known_range.png)

Gradient Boosting led the unseen-mass evaluation with **0.883** macro-F1 and **88.2%** accuracy (30 of 34 recordings). Its four errors were confined to the 1 g and 2.5 g folds, both measured on Day 3. It classified all 24 recordings with at least 5 g correctly. The 15 g and 20 g folds each contain two changed recordings. Each other mass fold contains five. [Per-mass scores](../results/tables/leave_one_mass_out.csv) · [Unseen-mass localisation confusion matrices](../results/figures/confusion_localisation_unseen_mass.png)

The unseen-mass models have 29 to 32 changed recordings per refit, compared with 22 to 24 in the known-range protocol. The different training sizes, validation schemes and reference assignments accompany the mass holdout, so the pooled scores quantify performance under their respective protocols. The experiment design also associates mass with measurement day. [Recording design](../results/figures/recording_design.png) · [Five-model comparison](../results/figures/model_comparison.png)

## Proposal ablations

All ablations use the known-range folds and fixed parameters. They train on the designated training partition. The scores below are means of test recording macro-F1 across folds, so they use a different training budget and averaging procedure from the pooled main scores.

- With Logistic Regression, modal features alone reached 0.679 macro-F1 for localisation, followed by spectral features (0.591), the combined representation (0.513), and time-domain features (0.298). The modal representation was also strongest in the detection ablation (0.573). [Feature comparison](../results/figures/ablation_feature_set.png)
- With time and frequency features, the 116 cm sensor had the highest single-sensor localisation score (0.405). Removing it produced the lowest score of the four leave-one-sensor-out settings (0.374). [Sensor comparison](../results/figures/ablation_sensor_subset.png)
- Across all 15 nonempty sensor subsets, mean localisation macro-F1 rose from 0.314 with one sensor to 0.394 with two, 0.467 with three and 0.550 with four. Detection stayed between 0.485 and 0.497 across the four sensor counts. Each subset uses the same time and Welch spectral representation. [Sensor-count table](../results/tables/sensor_count_results.csv) · [Sensor-count figure](../results/figures/sensor_count.png)
- Random Forest localisation rose from 0.342 with five training recordings to 0.599 with 12, averaging across the folds and nested subset repetitions. Detection Random Forest scores stayed near 0.47 over the tested range. Each detection training subset contains one reference recording. [Learning curves](../results/figures/learning_curve.png)
- Random Forest localisation scores were 0.542, 0.599 and 0.601 for depths 3, 6 and unlimited. The Logistic Regression score was 0.559 at C = 0.1 and 0.513 at C = 1.0. These comparisons offer descriptive evidence under a limited training budget. [Complexity comparison](../results/figures/ablation_model_complexity.png)

## Classroom technique comparisons

The comparisons use the same outer test recordings as the main experiment. Within the remaining records, two complementary inner folds each contain a distinct reference recording and all five locations. The unseen-mass inner folds also keep every changed recording at a given mass together. The search selects parameters by pooled inner validation recording macro-F1, then refits on the complete development set. The paired comparisons below use their own fixed controls and are scored on matched outer test recordings. [Inner CV manifest](../results/techniques/tables/inner_cv_manifest.csv) · [Complete technique metrics](../results/techniques/tables/metrics.csv)

### Signal representation, standardisation and tuning

For known-range Logistic Regression detection, time-domain features yielded 0.422 macro-F1, Welch spectral features 0.538 and time plus Welch 0.606. The modal representation reached 0.653. On unseen-mass localisation, the same classifier reached 0.863 with Welch features, 0.746 with time plus Welch and 0.773 with all features. Resonant response contains useful information for both tasks. The value of adding time statistics depends on the task and model. [Feature comparison](../results/techniques/figures/features.png)

Standardising training features raised fixed RBF SVM localisation macro-F1 from 0.292 to 0.533 in the known range and from 0.250 to 0.678 on unseen masses. This is consistent with scaling changing which predictors dominate the kernel distance. In the unseen-mass Logistic Regression tests, standardising raised detection from 0.514 to 0.659 and lowered localisation from 0.822 to 0.773. Both Logistic Regression arms converged with the same Newton–Cholesky solver. [Standardisation comparison](../results/techniques/figures/standardisation.png)

| Paired comparison | Fixed macro-F1 | Macro-F1 after inner CV tuning |
| --- | ---: | ---: |
| SVM detection, known range | 0.580 | 0.637 |
| SVM localisation, known range | 0.533 | 0.695 |
| Gradient Boosting localisation, unseen mass | 0.882 | 0.911 |
| Logistic Regression localisation, unseen mass | 0.773 | 0.854 |
| Logistic Regression detection, unseen mass | 0.659 | 0.564 |

The search chose a linear kernel with C = 0.1 in all three known-range SVM localisation folds. Detection selection is more sensitive to the single reference record in each inner training or validation block. The individual settings and scores for all five models are recorded with their folds. [Tuning figure](../results/techniques/figures/tuning.png) · [Grid trials](../results/techniques/tables/cv_trials.csv)

### PCA and ANOVA feature screening

At a fixed 95% variance threshold, unseen-mass Logistic Regression localisation used about 30 components on average from 122 predictors and scored 0.838, up from 0.773 without reduction. The PCA policy chosen solely by inner CV scored 0.773. Retained variance summarises variation in the inputs, and the preferred dimension depends on how much of that variation distinguishes the locations. [PCA figure](../results/techniques/figures/pca.png)

Selecting the ANOVA feature count by inner CV raised SVM localisation macro-F1 from 0.533 to 0.663 in the known range and from 0.678 to 0.772 on unseen masses. The corresponding unseen-mass detection score fell from 0.659 to 0.591. The ANOVA filter scores training-recording medians, giving each recording one value per predictor. In the fixed top-20 localisation variant, the mode-4 shape magnitude at 94 cm and the total spectral power at 116 cm appeared in all eight unseen-mass fits. Their selection frequency describes consistency in these folds. [ANOVA comparison](../results/techniques/figures/feature_selection.png) · [Feature frequencies](../results/techniques/tables/feature_stability.csv)

### Class imbalance

The reference class has 3 of 37 independent recordings (8.1%) and 41 of 387 accepted windows (10.6%). In the known-range Logistic Regression detector, adding class balance to recording weights raised macro-F1 from 0.471 to 0.580 and Balanced Accuracy from 0.485 to 0.608. Reference recall rose from 0 to 0.333, changed recall moved from 0.971 to 0.882, and overall accuracy moved from 89.2% to 83.8%. An always-changed classifier achieves 91.9% accuracy on the same recordings with 0.500 Balanced Accuracy. On unseen masses, class balancing recovered two reference test appearances for Logistic Regression and SVM. These appearances use the finite set of three independent reference recordings. [Class-weight comparison](../results/techniques/figures/class_weighting.png)

## Scope of the evidence

Each changed setup was recorded once. Estimating performance on an independent replicate of a previously seen exact changed setup requires repeated measurements. Class-level conclusions are limited to the five measured positions and controlled magnetic added masses on this beam. Independent reference measurements and replication across days would help quantify the detection false-alarm rate and distinguish mass effects from day effects. [Complete model metrics](../results/PROJECT_SUMMARY.md)
