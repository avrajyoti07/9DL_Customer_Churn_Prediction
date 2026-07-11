# Customer Churn Prediction — Artificial Neural Network (ANN)

🔗 **Repo:** [github.com/avrajyoti07/9DL_Customer_Churn_Prediction](https://github.com/avrajyoti07/9DL_Customer_Churn_Prediction)

A full **multi-layer artificial neural network** (built with `keras`) that predicts whether a bank customer will churn, based on real-world customer data. This is the ninth project in my Deep Learning starter phase, and the first in the series to move from toy/synthetic data to a real, messy tabular dataset that needs actual preprocessing — encoding categorical columns, scaling numeric ones, and handling a proper train/test split — before it can be fed into a network with hidden layers.

## What's in this repo

| File | Description |
|---|---|
| `4Customer_Churn_Pred_ANN.ipynb` | Main notebook — preprocessing, ANN architecture, training, and evaluation |
| `README.md` | You're here |

## Dataset

**Churn_Modelling.csv** — 10,000 bank customers, from Kaggle's [Credit Card Customer Churn Prediction](https://www.kaggle.com/datasets/rjmanoj/credit-card-customer-churn-prediction) dataset.

> **Note:** the notebook was originally run on Kaggle and loads the file from `/kaggle/input/credit-card-customer-churn-prediction/Churn_Modelling.csv`. To run it locally, download the CSV from the link above, place it alongside the notebook (or wherever you prefer), and update that path.

| Column | Description |
|---|---|
| `CreditScore` | Customer's credit score |
| `Geography` | Customer's country (France, Germany, Spain) |
| `Gender` | Male / Female |
| `Age` | Customer's age |
| `Tenure` | Years the customer has been with the bank |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products held |
| `HasCrCard` | Whether the customer has a credit card |
| `IsActiveMember` | Whether the customer is an active member |
| `EstimatedSalary` | Customer's estimated salary |
| `Exited` | Target — `1` if the customer churned, `0` if they stayed |

(`RowNumber`, `CustomerId`, and `Surname` are dropped early on — they're identifiers, not predictive signal.)

## What the notebook does

1. **Load and clean** — drop `RowNumber`, `CustomerId`, and `Surname`
2. **Explore categoricals** — check `value_counts()` for `Geography` and `Gender`
3. **One-hot encode** `Geography` and `Gender` with `pd.get_dummies(drop_first=True)`, turning them into `Geography_Germany`, `Geography_Spain`, and `Gender_Male` columns
4. **Split** into `X`/`y` and `train_test_split` (80/20, `random_state=0`)
5. **Scale** the features with `StandardScaler`, fit on the training set and applied to both train and test
6. **Build a 2-hidden-layer ANN** with `keras.Sequential`:
   - `Dense(11, activation='sigmoid', input_dim=11)`
   - `Dense(11, activation='sigmoid')`
   - `Dense(1, activation='sigmoid')` (output layer)
7. **Compile** with `Adam` + `binary_crossentropy`, and inspect the architecture with `model.summary()`
8. **Train** for 100 epochs, batch size 50, with a 20% validation split
9. **Predict, score, and plot** — generate predictions on the test set, compute `accuracy_score`, and plot training vs. validation loss and accuracy curves over the 100 epochs

## Concepts covered

- Preprocessing a real, messy tabular dataset for a neural network: dropping non-predictive ID columns, one-hot encoding categoricals, scaling numeric features
- Building a deeper ANN (two hidden layers) with `keras.Sequential`, beyond the single-neuron models from earlier projects
- Comparing training vs. validation curves to check whether a model is overfitting
- Reading a `model.summary()` to see parameter counts per layer

## Tech stack

- Python 3
- `pandas`, `numpy`
- `tensorflow` / `keras`
- `scikit-learn`
- `matplotlib`

## Getting started

**1. Clone the repo**
```bash
git clone https://github.com/avrajyoti07/9DL_Customer_Churn_Prediction.git
cd 9DL_Customer_Churn_Prediction
```

**2. Get the dataset**

Download `Churn_Modelling.csv` from [Kaggle](https://www.kaggle.com/datasets/rjmanoj/credit-card-customer-churn-prediction) and place it in the project folder, then update the `pd.read_csv(...)` path in the notebook to match.

**3. Install dependencies**
```bash
pip install pandas numpy tensorflow scikit-learn matplotlib
```

**4. Run the notebook**
```bash
jupyter notebook 4Customer_Churn_Pred_ANN.ipynb
```
Run all cells top to bottom.

## Results (as currently in the notebook)

Reported test accuracy: **79.75%** — see the note below before treating this number as final.

## Known issues worth fixing

1. **The scaler is computed but never actually used.** `X_train_trf` / `X_test_trf` are created with `StandardScaler`, but `model.fit()` and `model.predict()` are called on the raw, unscaled `X_train` / `X_test` instead. Since `Balance` and `EstimatedSalary` are in the tens of thousands while other features are single digits or `0`/`1`, this mismatch in scale can make it much harder for the sigmoid layers to learn effectively. Swapping in `X_train_trf` / `X_test_trf` for both `fit()` and `predict()` should let every feature contribute more evenly.

2. **`argmax` on a single-sigmoid output always returns 0.** The output layer is `Dense(1, activation='sigmoid')`, so `y_pred` has shape `(n, 1)` — a single column. Calling `.argmax(axis=-1)` on a one-column array always returns index `0` for every row, so `y_pred` ends up all zeros regardless of what the model actually predicted. That means the `0.7975` accuracy currently reported is really just measuring how many test customers didn't churn — the same number you'd get by always predicting "no churn." For a single sigmoid output, a threshold conversion like `(y_pred > 0.5).astype(int)` is the right approach (`argmax` is for multi-class softmax outputs, like in the [Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification) project, which has 10 output neurons).

Together, these mean the network's real performance hasn't actually been measured yet in the current notebook — fixing both should reveal a more meaningful accuracy number.

## Next steps

- [ ] Train and predict using `X_train_trf` / `X_test_trf` instead of the raw, unscaled arrays
- [ ] Replace `y_pred.argmax(axis=-1)` with `(y_pred > 0.5).astype(int)` and recompute accuracy
- [ ] Add a confusion matrix — churn datasets are often imbalanced, so accuracy alone can be misleading
- [ ] Try `relu` in the hidden layers instead of `sigmoid`, and/or add dropout
- [ ] Use `class_weight` in `model.fit()` if churners turn out to be underrepresented

## Related projects in this series

- [1. Perceptron Demo](https://github.com/avrajyoti07/1DL_Perceptron_demo)
- [2. Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification)
- [3. Activation Functions](https://github.com/avrajyoti07/3DL_Activation_Function)
- [4. Matrix Basics](https://github.com/avrajyoti07/4DL_Matrix_Basics)
- [5. Loss & Cost Functions](https://github.com/avrajyoti07/5DL_Loss_-_Cost_Function)
- [6. Gradient Descent](https://github.com/avrajyoti07/6DL_Gradient_Discent)
- [7. Perceptron Trick](https://github.com/avrajyoti07/7DL_Perceptron_Trick)
- [8. Hinge Loss Perceptron](https://github.com/avrajyoti07/8DL_Hinge_Loss_Perceptron)

## Author

Built by [avrajyoti07](https://github.com/avrajyoti07) as part of a Deep Learning learning journey.
Feel free to fork, star, or open an issue if you spot something to improve!

## License

This project is open source under the [MIT License](LICENSE).
