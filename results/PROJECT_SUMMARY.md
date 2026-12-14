# Held-out recording results

Each model was tuned on validation macro-F1 before refitting on the training and validation recordings. The tables pool held-out recording votes across the folds in each protocol.

## Change detection / Known mass range

The test pool contains 37 predictions from 37 distinct recordings.

| Model               |   Accuracy |   Macro-precision |   Macro-recall |   Macro-F1 |
|:--------------------|-----------:|------------------:|---------------:|-----------:|
| Logistic Regression |      0.811 |             0.551 |          0.593 |      0.557 |
| RBF SVM             |      0.811 |             0.551 |          0.593 |      0.557 |
| Random Forest       |      0.865 |             0.457 |          0.471 |      0.464 |
| Gradient Boosting   |      0.892 |             0.458 |          0.485 |      0.471 |
| MLP                 |      0.838 |             0.456 |          0.456 |      0.456 |

## Change localisation / Known mass range

The test pool contains 34 predictions from 34 distinct recordings.

| Model               |   Accuracy |   Macro-precision |   Macro-recall |   Macro-F1 |
|:--------------------|-----------:|------------------:|---------------:|-----------:|
| Logistic Regression |      0.735 |             0.767 |          0.742 |      0.747 |
| RBF SVM             |      0.618 |             0.639 |          0.633 |      0.621 |
| Random Forest       |      0.676 |             0.733 |          0.683 |      0.692 |
| Gradient Boosting   |      0.735 |             0.765 |          0.733 |      0.743 |
| MLP                 |      0.706 |             0.748 |          0.717 |      0.726 |

## Change detection / Unseen mass

The test pool contains 42 predictions from 37 distinct recordings.

| Model               |   Accuracy |   Macro-precision |   Macro-recall |   Macro-F1 |
|:--------------------|-----------:|------------------:|---------------:|-----------:|
| Logistic Regression |      0.857 |             0.925 |          0.625 |      0.659 |
| RBF SVM             |      0.810 |             0.671 |          0.596 |      0.611 |
| Random Forest       |      0.810 |             0.405 |          0.500 |      0.447 |
| Gradient Boosting   |      0.810 |             0.405 |          0.500 |      0.447 |
| MLP                 |      0.810 |             0.405 |          0.500 |      0.447 |

## Change localisation / Unseen mass

The test pool contains 34 predictions from 34 distinct recordings.

| Model               |   Accuracy |   Macro-precision |   Macro-recall |   Macro-F1 |
|:--------------------|-----------:|------------------:|---------------:|-----------:|
| Logistic Regression |      0.853 |             0.860 |          0.858 |      0.854 |
| RBF SVM             |      0.706 |             0.808 |          0.725 |      0.727 |
| Random Forest       |      0.735 |             0.815 |          0.742 |      0.752 |
| Gradient Boosting   |      0.882 |             0.900 |          0.892 |      0.883 |
| MLP                 |      0.765 |             0.798 |          0.775 |      0.776 |

## Reading the tables

The three reference recordings can recur in different unseen-mass folds. The localisation metrics pool one prediction for each changed recording in either protocol. The 15 g and 20 g fold scores use the two observed locations, 40 cm and 60 cm.

The split manifest gives every recording assignment. [Split manifest](tables/split_manifest.csv)
