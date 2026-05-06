''' Ejercicio 2 — Compuerta XOR
Demuestra por qué un solo perceptrón no puede resolver XOR y construye una red con capa oculta para resolverlo. 
Usa sigmoid y backpropagation para ajustar los pesos en 10.000 épocas. 
Genera la frontera de decisión visual que separa los casos.

La compuerta AND la resolvi con un solo perceptrón. 
XOR no se puede resolver así.
Es el problema clásico que demostró las limitaciones del perceptrón en los años 60.
XOR devuelve 1 solo cuando las entradas son distintas:
A  B  XOR 
0  0  0
0  1  1
1  0  1
1  1  0
No existe ninguna línea recta que separe los 1s de los 0s,
por eso necesitamos una red con capa oculta.'''

import numpy as np
import matplotlib.pyplot as plt


# ─────────────────────────────────────────
#  Dataset: tabla de verdad XOR
# ─────────────────────────────────────────
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])

y = np.array([[0], [1], [1], [0]])   # XOR: distintos → 1, iguales → 0


# ─────────────────────────────────────────
#  Funciones de activación
#  Usamos sigmoid: suave, derivable → permite backpropagation
# ─────────────────────────────────────────
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)


# ─────────────────────────────────────────
#  Arquitectura de la red
#  Entrada: 2 neuronas  (A, B)
#  Oculta:  4 neuronas  (aprende representaciones intermedias)
#  Salida:  1 neurona   (resultado XOR)
# ─────────────────────────────────────────
np.random.seed(42)

# Pesos capa 1: entrada → oculta  (2 entradas × 4 neuronas ocultas)
W1 = np.random.randn(2, 4) * 0.5
b1 = np.zeros((1, 4))

# Pesos capa 2: oculta → salida  (4 neuronas ocultas × 1 salida)
W2 = np.random.randn(4, 1) * 0.5
b2 = np.zeros((1, 1))

learning_rate = 0.1
epochs        = 10000
loss_history  = []

print("=" * 55)
print("  EJERCICIO 2 — Compuerta XOR (Red Neuronal Multicapa)")
print("=" * 55)
print("\nArquitectura: 2 → 4 → 1")
print(f"Épocas: {epochs}  |  Learning rate: {learning_rate}\n")
print(f"Pesos iniciales W1:\n{W1}\n")
print(f"Pesos iniciales W2:\n{W2}\n")


# ─────────────────────────────────────────
#  Entrenamiento: Forward + Backpropagation
# ─────────────────────────────────────────
for epoch in range(epochs):

    # ── Forward Pass ──────────────────────
    # Capa oculta
    z1     = np.dot(X, W1) + b1
    a1     = sigmoid(z1)

    # Capa de salida
    z2     = np.dot(a1, W2) + b2
    output = sigmoid(z2)

    # ── Loss: Error cuadrático medio ──────
    loss = np.mean((y - output) ** 2)
    loss_history.append(loss)

    # ── Backpropagation ───────────────────
    # Gradiente en la capa de salida
    d_output = (y - output) * sigmoid_derivative(output)

    # Gradiente en la capa oculta
    d_hidden = d_output.dot(W2.T) * sigmoid_derivative(a1)

    # ── Actualización de pesos ────────────
    W2 += a1.T.dot(d_output) * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    W1 += X.T.dot(d_hidden) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

    # Log cada 1000 épocas
    if (epoch + 1) % 1000 == 0:
        print(f"Época {epoch + 1:6d} | Loss: {loss:.6f}")


# ─────────────────────────────────────────
#  Verificación final
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  VERIFICACIÓN — Tabla de verdad XOR")
print("=" * 55)
print(f"{'A':>4} {'B':>4} | {'Esperado':>9} {'Obtenido':>9} {'Redondeado':>11} {'OK':>4}")
print("-" * 55)

all_correct = True
for i in range(len(X)):
    z1  = np.dot(X[i], W1) + b1
    a1  = sigmoid(z1)
    z2  = np.dot(a1, W2) + b2
    out = sigmoid(z2)[0][0]
    pred = round(out)
    ok = "✅" if pred == y[i][0] else "❌"
    if pred != y[i][0]:
        all_correct = False
    print(f"{int(X[i][0]):>4} {int(X[i][1]):>4} | {int(y[i][0]):>9} {out:>9.4f} {pred:>11}  {ok}")

print("\n" + ("✅ Todos los casos correctos!" if all_correct else "❌ Hay errores"))

print(f"\nPesos finales W1:\n{W1}\n")
print(f"Pesos finales W2:\n{W2}")


# ─────────────────────────────────────────
#  Gráficos
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ── Gráfico 1: curva de loss ──
axes[0].plot(loss_history, color='steelblue', linewidth=1.5)
axes[0].set_title("Evolución del Loss — XOR")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("MSE Loss")
axes[0].grid(True, linestyle='--', alpha=0.6)

# ── Gráfico 2: frontera de decisión ──
h = 0.01
x_min, x_max = -0.5, 1.5
y_min, y_max = -0.5, 1.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

grid = np.c_[xx.ravel(), yy.ravel()]
a1_grid  = sigmoid(np.dot(grid, W1) + b1)
zz       = sigmoid(np.dot(a1_grid, W2) + b2).reshape(xx.shape)

axes[1].contourf(xx, yy, zz, levels=50, cmap='RdYlGn', alpha=0.8)
axes[1].contour(xx, yy, zz, levels=[0.5], colors='black', linewidths=2)

colors = ['red' if label == 0 else 'green' for label in y.flatten()]
axes[1].scatter(X[:, 0], X[:, 1], c=colors, s=200,
                edgecolors='black', zorder=5)

for i, (xi, yi) in enumerate(X):
    axes[1].annotate(f"XOR={y[i][0]}", (xi, yi),
                     textcoords="offset points", xytext=(8, 8), fontsize=10)

axes[1].set_title("Frontera de decisión — XOR")
axes[1].set_xlabel("Entrada A")
axes[1].set_ylabel("Entrada B")
axes[1].grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig("resultado_XOR.png", dpi=120)
plt.show()
print("\n📊 Gráfico guardado como 'resultado_XOR.png'")