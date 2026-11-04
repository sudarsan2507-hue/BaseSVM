# BaseSVM

A linear support vector machine written from scratch in plain Python, with no libraries.
It predicts pass or fail from hours studied, and shows how the hinge loss and L2
regularization actually update the weight and bias.

## How it works

The model is `f(x) = w*x + b`, trained by stochastic sub-gradient descent on the hinge loss
with L2 regularization (`lr = 0.01`, `reg = 0.01`, 2000 epochs):

- if a sample is outside the margin (`y * f(x) >= 1`), only the regularization term shrinks `w`
- otherwise `w` and `b` are pushed toward classifying it correctly

Labels are `-1` (fail) and `+1` (pass), the form the SVM objective uses directly.

## Data

| File | Rows | Use |
|---|---|---|
| `data/svm_hours.csv` | 50 | full dataset, columns `x` (hours) and `y` (label) |
| `data/svm_hours_train.csv` | 40 | 80% training split |
| `data/svm_hours_test.csv` | 10 | 20% test split |

## Run

```bash
python train_svm.py
```

Output on the included data:

```
Weight: 2.057369
Bias: -9.040000
Training accuracy: 1.00
Test accuracy: 1.00
```

The decision boundary is where `w*x + b = 0`, at about 4.4 hours. The script also prints
the decision value for every test sample.

## License

[MIT](LICENSE)
