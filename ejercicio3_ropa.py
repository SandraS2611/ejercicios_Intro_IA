''' Ejercicio 3 — Fashion MNIST
Carga 70.000 imágenes de prendas de vestir y entrena una red neuronal densa para clasificarlas en 10 categorías. 
Normaliza los datos, entrena 15 épocas con Keras y muestra predicciones con verde/rojo según si acertó o no.
Accuracy esperado: ~88%.
Dataset de 70.000 imágenes de prendas de vestir, 
cada una de 28×28 píxeles en escala de grises, divididas en 10 categorías:
Número Categoría 
0      Remera
1      Pantalón
2      Pullover
3      Vestido
4      Campera
5      Sandalia
6      Camisa
7      Zapatilla
8      Cartera
9      Bota
TensorFlow lo descarga automáticamente, no se necesita nada extra.'''

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras # type: ignore


# ─────────────────────────────────────────
#  Nombres de las clases
# ─────────────────────────────────────────
class_names = [
    "Remera", "Pantalon", "Pullover", "Vestido", "Campera",
    "Sandalia", "Camisa", "Zapatilla", "Cartera", "Bota"
]


# ─────────────────────────────────────────
#  1. Cargar y preparar los datos
#  70.000 imágenes 28x28 en escala de grises
#  60.000 entrenamiento / 10.000 test
# ─────────────────────────────────────────
print("=" * 55)
print("  EJERCICIO 3 — Clasificación Fashion MNIST")
print("=" * 55)
print("\n📦 Cargando dataset...")

(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

# Normalizar píxeles de [0-255] a [0-1]
# Esto acelera el entrenamiento y estabiliza los gradientes
X_train = X_train / 255.0
X_test  = X_test  / 255.0


# ─────────────────────────────────────────
#  2. Visualizar algunas imágenes del dataset
# ─────────────────────────────────────────
plt.figure(figsize=(12, 5))
for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(X_train[i], cmap='gray')
    plt.title(class_names[y_train[i]], fontsize=8)
    plt.axis('off')
plt.suptitle("Muestras del dataset Fashion MNIST", fontsize=12)
plt.tight_layout()
plt.savefig("muestras_fashion.png", dpi=120)
plt.show()
print("\n📊 Muestras guardadas como 'muestras_fashion.png'")


# ─────────────────────────────────────────
#  3. Construir el modelo
#  Flatten: convierte imagen 28x28 → vector de 784
#  Dense 128: capa oculta con activación ReLU
#  Dropout: apaga neuronas al azar para evitar overfitting
#  Dense 10: capa de salida, una neurona por clase
# ─────────────────────────────────────────
print("\n🧠 Construyendo el modelo...")

model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


# ─────────────────────────────────────────
#  4. Entrenar el modelo
# ─────────────────────────────────────────
print("\n🚀 Entrenando...")

history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)


# ─────────────────────────────────────────
#  5. Evaluar en datos de test
# ─────────────────────────────────────────
print("\n📊 Evaluando en datos de test...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n  Loss en test:     {test_loss:.4f}")
print(f"  Accuracy en test: {test_acc * 100:.2f}%")


# ─────────────────────────────────────────
#  6. Gráficos de entrenamiento
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'],     label='Train', color='steelblue')
axes[0].plot(history.history['val_accuracy'], label='Val',   color='orange')
axes[0].set_title("Accuracy por época")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.6)

# Loss
axes[1].plot(history.history['loss'],     label='Train', color='steelblue')
axes[1].plot(history.history['val_loss'], label='Val',   color='orange')
axes[1].set_title("Loss por época")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("entrenamiento_fashion.png", dpi=120)
plt.show()
print("📊 Gráfico guardado como 'entrenamiento_fashion.png'")


# ─────────────────────────────────────────
#  7. Predicciones visuales
#  Muestra 15 imágenes con predicción vs real
# ─────────────────────────────────────────
predictions = model.predict(X_test)

plt.figure(figsize=(15, 6))
for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(X_test[i], cmap='gray')

    pred_class = np.argmax(predictions[i])
    real_class = y_test[i]
    color = 'green' if pred_class == real_class else 'red'

    plt.title(
        f"Pred: {class_names[pred_class]}\nReal: {class_names[real_class]}",
        color=color, fontsize=7
    )
    plt.axis('off')

plt.suptitle("Predicciones (verde=correcto, rojo=error)", fontsize=11)
plt.tight_layout()
plt.savefig("predicciones_fashion.png", dpi=120)
plt.show()
print("📊 Predicciones guardadas como 'predicciones_fashion.png'")
print("\n✅ Ejercicio 3 completado!")