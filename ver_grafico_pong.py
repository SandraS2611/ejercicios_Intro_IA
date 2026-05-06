import pickle
import numpy as np
import matplotlib.pyplot as plt

# Cargar checkpoint
model = pickle.load(open('pong_checkpoint.p', 'rb'))
print("✅ Checkpoint cargado")
print("Esto solo regenera el gráfico — el entrenamiento ya está guardado")