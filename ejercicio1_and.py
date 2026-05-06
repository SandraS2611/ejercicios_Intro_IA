'''Ejercicio 1 — Compuerta AND
Simula una neurona artificial (perceptrón) que aprende la lógica de una compuerta AND. 
Arranca con pesos aleatorios, se equivoca, y los ajusta solo usando la regla del perceptrón hasta que clasifica correctamente los 4 casos posibles. 
Grafica cómo baja el error época a época. '''

import numpy as np
import matplotlib.pyplot as plt


# ─────────────────────────────────────────
#  Dataset: tabla de verdad AND
#  [A, B, Bias]  →  salida esperada
# ─────────────────────────────────────────
X = np.array([
    [0, 0, 1],   # A=0, B=0
    [0, 1, 1],   # A=0, B=1
    [1, 0, 1],   # A=1, B=0
    [1, 1, 1],   # A=1, B=1
])

y = np.array([0, 0, 0, 1])   # solo AND(1,1) = 1


# ─────────────────────────────────────────
#  Función de activación: escalón (Heaviside)
#  si suma >= 0 → 1, si no → 0
# ─────────────────────────────────────────
def step_function(x):
    return 1 if x >= 0 else 0


# ─────────────────────────────────────────
#  Perceptrón: entrenamiento
# ─────────────────────────────────────────
np.random.seed(42)
weights = np.random.uniform(-1, 1, 3)   # w1, w2, w_bias
learning_rate = 0.1
epochs = 20

print("=" * 50)
print("  EJERCICIO 1 — Compuerta AND (Perceptrón Simple)")
print("=" * 50)
print("\nPesos iniciales (aleatorios):")
print(f"  w1={weights[0]:.4f}  w2={weights[1]:.4f}  w_bias={weights[2]:.4f}\n")

errors_per_epoch = []

for epoch in range(epochs):
    total_error = 0

    for i in range(len(X)):
        # Forward pass: calcular suma ponderada
        weighted_sum = np.dot(X[i], weights)
        prediction   = step_function(weighted_sum)

        # Calcular error
        error = y[i] - prediction
        total_error += abs(error)

        # Actualizar pesos si hay error (regla del perceptrón)
        if error != 0:
            weights += learning_rate * error * X[i]

    errors_per_epoch.append(total_error)

    print(f"Época {epoch + 1:2d} | Error total: {total_error} "
          f"| Pesos → w1={weights[0]:.4f}  w2={weights[1]:.4f}  w_bias={weights[2]:.4f}")

    # Detener si convergió
    if total_error == 0:
        print(f"\n✅ Convergió en la época {epoch + 1}")
        break


# ─────────────────────────────────────────
#  Verificación final
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("  VERIFICACIÓN — Tabla de verdad AND")
print("=" * 50)
print(f"{'A':>4} {'B':>4} | {'Esperado':>9} {'Obtenido':>9} {'OK':>4}")
print("-" * 40)

all_correct = True
for i in range(len(X)):
    weighted_sum = np.dot(X[i], weights)
    pred = step_function(weighted_sum)
    ok = "✅" if pred == y[i] else "❌"
    if pred != y[i]:
        all_correct = False
    print(f"{int(X[i][0]):>4} {int(X[i][1]):>4} | {y[i]:>9} {pred:>9}  {ok}")

print("\n" + ("✅ Todos los casos correctos!" if all_correct else "❌ Hay errores — revisar pesos"))


# ─────────────────────────────────────────
#  Gráfico: evolución del error
# ─────────────────────────────────────────
plt.figure(figsize=(8, 4))
plt.plot(range(1, len(errors_per_epoch) + 1), errors_per_epoch,
         marker='o', color='steelblue', linewidth=2, markersize=6)
plt.title("Evolución del error — Compuerta AND")
plt.xlabel("Época")
plt.ylabel("Error total")
plt.xticks(range(1, len(errors_per_epoch) + 1))
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("error_AND.png", dpi=120)
plt.show()
print("\n📊 Gráfico guardado como 'error_AND.png'")