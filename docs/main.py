import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

total = 1000
n0 = total // 2
n1 = total - n0

X0_all, y0_all = make_classification(
    n_samples=total, n_features=2, n_informative=2, n_redundant=0,
    n_classes=2, n_clusters_per_class=1, flip_y=0.0, class_sep=1.5,
    random_state=42
)
X0 = X0_all[y0_all == 0][:n0]
y0 = np.zeros((len(X0), 1), dtype=int)

X1_all, y1_all = make_classification(
    n_samples=total, n_features=2, n_informative=2, n_redundant=0,
    n_classes=2, n_clusters_per_class=2, flip_y=0.0, class_sep=1.5,
    random_state=42
)
X1 = X1_all[y1_all == 1][:n1]
y1 = np.ones((len(X1), 1), dtype=int)

X = np.vstack([X0, X1]).astype(np.float64)
y = np.vstack([y0, y1])

rng = np.random.default_rng(42)
perm = rng.permutation(len(X))
X, y = X[perm], y[perm]

n_train = int(0.8 * len(X))
X_train, y_train = X[:n_train], y[:n_train]
X_test,  y_test  = X[n_train:], y[n_train:]

mu = X_train.mean(axis=0)
sd = X_train.std(axis=0) + 1e-9
X_train = (X_train - mu) / sd
X_test  = (X_test  - mu) / sd

hidden_units = 8
epochs = 400
lr = 0.1

rng = np.random.default_rng(1)
W1 = rng.normal(0.0, np.sqrt(1.0 / X_train.shape[1]), size=(X_train.shape[1], hidden_units))
b1 = np.zeros((1, hidden_units))
W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_units), size=(hidden_units, 1))
b2 = np.zeros((1, 1))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

loss_history = []
N = len(X_train)

for ep in range(1, epochs + 1):
    z1 = X_train @ W1 + b1
    h1 = np.tanh(z1)
    z2 = h1 @ W2 + b2
    y_prob = sigmoid(z2)
    eps = 1e-12
    p = np.clip(y_prob, eps, 1 - eps)
    loss = -np.mean(y_train * np.log(p) + (1 - y_train) * np.log(1 - p))
    loss_history.append(loss)
    dz2 = (y_prob - y_train) / N
    dW2 = h1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)
    dh1 = dz2 @ W2.T
    dz1 = dh1 * (1.0 - h1**2)
    dW1 = X_train.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)
    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1
    if ep == 1 or ep % max(1, epochs // 10) == 0:
        acc_train = ((y_prob >= 0.5).astype(int) == y_train).mean()
        print(f"epoch {ep:4d} | loss {loss:.4f} | acc {acc_train:.3f}")

h1_test = np.tanh(X_test @ W1 + b1)
y_prob_test = sigmoid(h1_test @ W2 + b2)

acc_train = ((y_prob >= 0.5).astype(int) == y_train).mean()
acc_test  = ((y_prob_test >= 0.5).astype(int) == y_test).mean()

print(f"treino: {acc_train:.3f}")
print(f"teste: {acc_test:.3f}")

plt.figure()
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("BCE loss")
plt.title("Treino — BCE")
plt.tight_layout()
plt.show()
