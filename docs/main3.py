import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

total = 1500
por_classe = total // 3

# classe 0 com 2 clusters
X0_all, y0_all = make_classification(
    n_samples=total, n_features=4, n_informative=4, n_redundant=0,
    n_classes=3, n_clusters_per_class=2, random_state=42
)
X0 = X0_all[y0_all == 0][:por_classe]
y0 = np.zeros((len(X0), 1), dtype=int)

# classe 1 com 3 clusters
X1_all, y1_all = make_classification(
    n_samples=total, n_features=4, n_informative=4, n_redundant=0,
    n_classes=3, n_clusters_per_class=3, random_state=42
)
X1 = X1_all[y1_all == 1][:por_classe]
y1 = np.ones((len(X1), 1), dtype=int)

# classe 2 com 4 clusters
X2_all, y2_all = make_classification(
    n_samples=total, n_features=4, n_informative=4, n_redundant=0,
    n_classes=3, n_clusters_per_class=4, random_state=42
)
X2 = X2_all[y2_all == 2][:por_classe]
y2 = 2*np.ones((len(X2), 1), dtype=int)

X = np.vstack([X0, X1, X2]).astype(np.float64)
y = np.vstack([y0, y1, y2]).ravel()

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

C = 3
Y_train = np.zeros((y_train.shape[0], C), dtype=float)
Y_train[np.arange(y_train.shape[0]), y_train] = 1.0

H1, H2 = 32, 16
epochs = 400
lr = 0.1

rng = np.random.default_rng(1)
W1 = rng.normal(0.0, np.sqrt(1.0 / X_train.shape[1]), size=(X_train.shape[1], H1))
b1 = np.zeros((1, H1))
W2 = rng.normal(0.0, np.sqrt(1.0 / H1), size=(H1, H2))
b2 = np.zeros((1, H2))
W3 = rng.normal(0.0, np.sqrt(1.0 / H2), size=(H2, C))
b3 = np.zeros((1, C))

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

loss_hist = []
N = len(X_train)

for ep in range(1, epochs + 1):
    z1 = X_train @ W1 + b1
    h1 = np.tanh(z1)
    z2 = h1 @ W2 + b2
    h2 = np.tanh(z2)
    z3 = h2 @ W3 + b3
    P  = softmax(z3)

    eps = 1e-12
    loss = -np.mean(np.sum(Y_train * np.log(P + eps), axis=1))
    loss_hist.append(loss)

    dZ3 = (P - Y_train) / N
    dW3 = h2.T @ dZ3
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    dH2 = dZ3 @ W3.T
    dZ2 = dH2 * (1.0 - h2**2)
    dW2 = h1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dH1 = dZ2 @ W2.T
    dZ1 = dH1 * (1.0 - h1**2)
    dW1 = X_train.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    W3 -= lr * dW3; b3 -= lr * db3
    W2 -= lr * dW2; b2 -= lr * db2
    W1 -= lr * dW1; b1 -= lr * db1

    if ep == 1 or ep % max(1, epochs // 10) == 0:
        pred_tr = np.argmax(P, axis=1)
        acc_tr = (pred_tr == y_train).mean()
        print(f"epoch {ep:4d} | loss {loss:.4f} | acc {acc_tr:.3f}")

h1_te = np.tanh(X_test @ W1 + b1)
h2_te = np.tanh(h1_te @ W2 + b2)
P_te  = softmax(h2_te @ W3 + b3)
pred_tr = np.argmax(P, axis=1)
pred_te = np.argmax(P_te, axis=1)

acc_train = (pred_tr == y_train).mean()
acc_test  = (pred_te == y_test).mean()

print(f"treino: {acc_train:.3f}")
print(f"teste: {acc_test:.3f}")

plt.figure()
plt.plot(loss_hist)
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy")
plt.title("Treino — CE")
plt.tight_layout()
plt.show()
