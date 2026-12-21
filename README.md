# Vehicle-Maintenance-Prediction-ML-
This project explores machine-learning models for predicting an engine's condition from sensor measurements. The target column is `Engine Condition`; the input features are engine RPM, oil and fuel pressure, coolant pressure, and oil and coolant temperature.

## Project files

- `engine_data.csv` - sensor data and the `Engine Condition` label used by the scripts.
- `vehiclemaintainer.py` - explores the data, balances the training data, trains and evaluates an SVM and a tuned K-nearest neighbors classifier, and displays plots and evaluation metrics.
- `rf_tune_temp.py` - trains a baseline and grid-search-tuned Random Forest, then reports classification metrics and a threshold selected using the test set.

The scripts display charts and print results in the terminal. This is an experimental machine-learning project, not a validated engine diagnostic or maintenance system.

## Requirements

Python 3 and the following packages:

```powershell
python -m pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

## Run

From the project directory:

```powershell
python vehiclemaintainer.py
```

To run the Random Forest experiment:

```powershell
python rf_tune_temp.py
```

`rf_tune_temp.py` currently reads the CSV using a machine-specific absolute path. If your project is in a different location, change that path in the script to `engine_data.csv` (or to the correct path for your setup) before running it.

## Notes

- Keep `engine_data.csv` in the project directory when running `vehiclemaintainer.py`.
- The scripts split data into training and test sets and use random oversampling to balance the training data.
- The main script shows data distributions, ROC and confusion-matrix plots, and accuracy, precision, recall, and F1 results.
