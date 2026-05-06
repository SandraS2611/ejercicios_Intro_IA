''' Ejercicio 4 — Dígitos MNIST
Simila al anterior pero usa una red convolucional (CNN) para reconocer dígitos del 0 al 9 escritos a mano. 
Las capas Conv2D detectan bordes y formas antes de clasificar. 
Incluye una matriz de confusión que muestra exactamente en qué dígitos se equivoca el modelo. 
Accuracy esperado: ~99%.'''

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras # type: ignore


# ─────────────────────────────────────────
#  1. Cargar y preparar los datos
#  70.000 imágenes 28x28 dígitos escritos a mano
#  60.000 entrenamiento / 10.000 test
# ─────────────────────────────────────────
print("=" * 55)
print("  EJERCICIO 4 — Clasificación de Dígitos (MNIST)")
print("=" * 55)
print("\n📦 Cargando dataset...")

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

# Normalizar píxeles de [0-255] a [0-1]
X_train = X_train / 255.0
X_test  = X_test  / 255.0

# Reshape para CNN: agrega canal de color (escala de grises = 1 canal)
# De (60000, 28, 28) → (60000, 28, 28, 1)
X_train_cnn = X_train.reshape(-1, 28, 28, 1)
X_test_cnn  = X_test.reshape(-1, 28, 28, 1)


# ─────────────────────────────────────────
#  2. Visualizar algunas imágenes del dataset
# ─────────────────────────────────────────
plt.figure(figsize=(12, 5))
for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(X_train[i], cmap='gray')
    plt.title(f"Dígito: {y_train[i]}", fontsize=8)
    plt.axis('off')
plt.suptitle("Muestras del dataset MNIST", fontsize=12)
plt.tight_layout()
plt.savefig("muestras_digitos.png", dpi=120)
plt.show()
print("\n📊 Muestras guardadas como 'muestras_digitos.png'")


# ─────────────────────────────────────────
#  3. Construir el modelo CNN
#  Usamos una red convolucional (CNN) — ideal para imágenes
#
#  Conv2D: detecta patrones locales (bordes, curvas)
#  MaxPooling: reduce dimensiones conservando lo importante
#  Flatten: convierte mapa de características → vector
#  Dense: capas fully connected para clasificación final
# ─────────────────────────────────────────
print("\n🧠 Construyendo modelo CNN...")

model = keras.Sequential([
    # Bloque convolucional 1
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D((2, 2)),

    # Bloque convolucional 2
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),

    # Clasificador
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.3),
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
    X_train_cnn, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)


# ─────────────────────────────────────────
#  5. Evaluar en datos de test
# ─────────────────────────────────────────
print("\n📊 Evaluando en datos de test...")
test_loss, test_acc = model.evaluate(X_test_cnn, y_test, verbose=0)
print(f"\n  Loss en test:     {test_loss:.4f}")
print(f"  Accuracy en test: {test_acc * 100:.2f}%")


# ─────────────────────────────────────────
#  6. Gráficos de entrenamiento
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'],     label='Train', color='steelblue')
axes[0].plot(history.history['val_accuracy'], label='Val',   color='orange')
axes[0].set_title("Accuracy por época — MNIST")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.6)

# Loss
axes[1].plot(history.history['loss'],     label='Train', color='steelblue')
axes[1].plot(history.history['val_loss'], label='Val',   color='orange')
axes[1].set_title("Loss por época — MNIST")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("entrenamiento_digitos.png", dpi=120)
plt.show()
print("📊 Gráfico guardado como 'entrenamiento_digitos.png'")


# ─────────────────────────────────────────
#  7. Predicciones visuales con nivel de confianza
# ─────────────────────────────────────────
predictions = model.predict(X_test_cnn)

plt.figure(figsize=(15, 6))
for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(X_test[i], cmap='gray')

    pred_class  = np.argmax(predictions[i])
    confidence  = np.max(predictions[i]) * 100
    real_class  = y_test[i]
    color       = 'green' if pred_class == real_class else 'red'

    plt.title(
        f"Pred: {pred_class} ({confidence:.0f}%)\nReal: {real_class}",
        color=color, fontsize=7
    )
    plt.axis('off')

plt.suptitle("Predicciones CNN — MNIST (verde=correcto, rojo=error)", fontsize=11)
plt.tight_layout()
plt.savefig("predicciones_digitos.png", dpi=120)
plt.show()
print("📊 Predicciones guardadas como 'predicciones_digitos.png'")


# ─────────────────────────────────────────
#  8. Matriz de confusión
#  Muestra dónde se equivoca el modelo
# ─────────────────────────────────────────
from sklearn.metrics import confusion_matrix  # noqa: E402
import seaborn as sns  # noqa: E402

y_pred = np.argmax(predictions, axis=1)
cm     = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.title("Matriz de Confusión — MNIST")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.tight_layout()
plt.savefig("confusion_digitos.png", dpi=120)
plt.show()
print("📊 Matriz de confusión guardada como 'confusion_digitos.png'")
print("\n✅ Ejercicio 4 completado!")