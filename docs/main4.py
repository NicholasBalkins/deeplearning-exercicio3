import numpy as np

np.set_printoptions(precision=10, suppress=False)

x = np.array([[0.5],
              [-0.2]], dtype=np.float64)
y = 1.0

W1 = np.array([[ 0.3, -0.1],
               [ 0.2,  0.4]], dtype=np.float64)
b1 = np.array([[ 0.1],
               [-0.2]], dtype=np.float64)

W2 = np.array([[ 0.5, -0.3]], dtype=np.float64)
b2 = np.array([[0.2]], dtype=np.float64)

def tanh(z):
    return np.tanh(z)

def dtanh_from_a(a):
    return 1.0 - a**2

z1 = W1 @ x + b1
h1 = tanh(z1)
u2 = W2 @ h1 + b2
yhat = tanh(u2)

L = (y - yhat)**2

dL_dyhat = 2.0*(yhat - y)
dL_du2 = dL_dyhat * dtanh_from_a(yhat)

dW2 = dL_du2 @ h1.T
db2 = dL_du2.copy()

dL_dh1 = W2.T @ dL_du2
dL_dz1 = dL_dh1 * dtanh_from_a(h1)
dW1 = dL_dz1 @ x.T
db1 = dL_dz1.copy()

eta = 0.1
W2_new = W2 - eta * dW2
b2_new = b2 - eta * db2
W1_new = W1 - eta * dW1
b1_new = b1 - eta * db1

print("ENTRADAS")
print("x:\n", x)
print("y:", float(y))

print("\nPARÂMETROS (iniciais)")
print("W1:\n", W1)
print("b1:\n", b1)
print("W2:\n", W2)
print("b2:\n", b2)

print("\nFORWARD (propagação)")
print("z1:\n", z1)
print("h1 = tanh(z1):\n", h1)
print("u2 = W2@h1 + b2:\n", u2)
print("yhat = tanh(u2):", float(yhat))

print("\nLOSS")
print("L = (y - yhat)^2:", float(L))

print("\ngradientes")
print("dL/dyhat:", float(dL_dyhat))
print("dL/du2:", float(dL_du2))
print("dW2:\n", dW2)
print("db2:\n", db2)
print("dL/dh1:\n", dL_dh1)
print("dL/dz1:\n", dL_dz1)
print("dW1:\n", dW1)
print("db1:\n", db1)

print("\nPARÂMETROS ATUALIZADOS (eta = 0.1)")
print("W2_novo:\n", W2_new)
print("b2_novo:\n", b2_new)
print("W1_novo:\n", W1_new)
print("b1_novo:\n", b1_new)
