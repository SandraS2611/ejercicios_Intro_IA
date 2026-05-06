'''Ejercicio 5 — Pong (Aprendizaje por Refuerzo)
Un agente aprende a jugar Pong solo, sin instrucciones, 
recibiendo +1 cuando gana un punto y -1 cuando lo pierde. 
Usa Policy Gradient para aprender qué movimientos son buenos con el tiempo. 
Es aprendizaje por prueba y error puro, igual que aprender a andar en bicicleta.

El agente empieza sin saber nada -21 significa que perdió todos los puntos del partido. 
Va a tardar cientos de episodios antes de mejorar notablemente.
El progreso real se ve así a lo largo del tiempo:
Episodios  Recompensa media  Qué está pasando 
1-50~      -21               Juega al azar, pierde todo 
50-200~    -18 a -15         Empieza a conectar la pelota
200-500~   -10 a -5          Ya defiende algunos puntos
500+~       0 a +5           Compite de verdad'''

import numpy as np
import matplotlib.pyplot as plt
import pickle
import ale_py
import gymnasium as gym

gym.register_envs(ale_py)

print("=" * 55)
print("  EJERCICIO 5 — Ping Pong (Aprendizaje por Refuerzo)")
print("=" * 55)


# ─────────────────────────────────────────
#  Hiperparámetros
# ─────────────────────────────────────────
H             = 200       # neuronas en la capa oculta
batch_size    = 5        # episodios antes de actualizar pesos
learning_rate = 1e-4
gamma         = 0.99      # factor de descuento de recompensas
decay_rate    = 0.99      # para el optimizador RMSProp
resume        = True     # reanudar desde checkpoint guardado
#resume        = False
max_episodes  = 30      # episodios máximos de entrenamiento
D             = 80 * 80   # dimensión del frame preprocesado (6400)


# ─────────────────────────────────────────
#  Preprocesamiento del frame
#  Reduce imagen 210x160x3 → vector de 6400
# ─────────────────────────────────────────
def preprocess(frame):
    frame = frame[35:195]           # recortar área de juego
    frame = frame[::2, ::2, 0]      # reducir a la mitad (80x80), canal rojo
    frame[frame == 144] = 0         # eliminar fondo color 1
    frame[frame == 109] = 0         # eliminar fondo color 2
    frame[frame != 0]   = 1         # paletas y pelota = 1
    return frame.astype(float).ravel()   # shape: (6400,)


# ─────────────────────────────────────────
#  Funciones de activación
# ─────────────────────────────────────────
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ─────────────────────────────────────────
#  Forward pass
#  x shape:    (D,)   = (6400,)
#  W1 shape:   (H, D) = (200, 6400)
#  h shape:    (H,)   = (200,)
#  W2 shape:   (H,)   = (200,)
#  output:     scalar (probabilidad de subir)
# ─────────────────────────────────────────
def forward(x, model):
    h    = np.dot(model['W1'], x)   # (200,)
    h    = np.maximum(0, h)         # ReLU → (200,)
    logp = np.dot(model['W2'], h)   # scalar
    p    = sigmoid(logp)            # scalar
    return p, h


# ─────────────────────────────────────────
#  Descuento de recompensas
#  rewards shape: (T,)  → discounted shape: (T,)
# ─────────────────────────────────────────
def discount_rewards(r):
    discounted = np.zeros_like(r, dtype=float)
    running    = 0.0
    for t in reversed(range(len(r))):
        if r[t] != 0:
            running = 0.0           # reset al final de cada punto
        running       = running * gamma + r[t]
        discounted[t] = running
    discounted -= discounted.mean()
    discounted /= (discounted.std() + 1e-8)
    return discounted               # shape: (T,)


# ─────────────────────────────────────────
#  Inicializar pesos o cargar checkpoint
# ─────────────────────────────────────────
if resume:
    try:
        model = pickle.load(open('pong_checkpoint.p', 'rb'))
        print("✅ Checkpoint cargado")
    except FileNotFoundError:
        resume = False
        print("⚠️  No se encontró checkpoint, iniciando desde cero")

if not resume:
    model = {
        'W1': np.random.randn(H, D) / np.sqrt(D),  # (200, 6400)
        'W2': np.random.randn(H)    / np.sqrt(H),  # (200,)
    }
    print("🎲 Pesos inicializados aleatoriamente")

grad_buffer   = {k: np.zeros_like(v) for k, v in model.items()}
rmsprop_cache = {k: np.zeros_like(v) for k, v in model.items()}


# ─────────────────────────────────────────
#  Entorno de juego
# ─────────────────────────────────────────
#env = gym.make('ALE/Pong-v5', render_mode='human') # Para ver el juego en acción
env = gym.make('ALE/Pong-v5', render_mode=None) # Para no ver el juego en acción

print(f"\n🎮 Entorno: {env.spec.id}")
print("📋 Hiperparámetros:")
print(f"   Neuronas ocultas : {H}")
print(f"   Learning rate    : {learning_rate}")
print(f"   Batch size       : {batch_size} episodios")
print(f"   Gamma (descuento): {gamma}")
print(f"   Máx episodios    : {max_episodes}\n")


# ─────────────────────────────────────────
#  Loop de entrenamiento
# ─────────────────────────────────────────
observation, _ = env.reset()
prev_frame      = None

# Buffers — cada elemento es 1D
xs      = []   # frames de entrada:    cada uno (6400,)
hs      = []   # activaciones ocultas: cada uno (200,)
dlogps  = []   # gradientes de política: scalar
rewards = []   # recompensas: scalar

episode_number = 0
reward_sum     = 0.0
running_reward = None
reward_history = []

print("🚀 Iniciando entrenamiento...\n")

while episode_number < max_episodes:

    # Diferencia entre frame actual y anterior
    cur_frame  = preprocess(observation)          # (6400,)
    x          = cur_frame - prev_frame if prev_frame is not None \
                 else np.zeros(D)                 # (6400,)
    prev_frame = cur_frame

    # Forward pass
    aprob, h = forward(x, model)
    # aprob: scalar,  h: (200,)

    # Samplear acción
    action = 2 if np.random.uniform() < aprob else 3

    # Guardar — todo 1D
    xs.append(x)                          # (6400,)
    hs.append(h)                          # (200,)
    y = 1.0 if action == 2 else 0.0
    dlogps.append(float(y - aprob))       # scalar → float

    # Ejecutar acción
    observation, reward, terminated, truncated, _ = env.step(action)
    reward_sum += float(reward)
    rewards.append(float(reward))

    done = terminated or truncated

    if done:
        episode_number += 1

        # Armar matrices del episodio
        epx     = np.array(xs)       # (T, 6400)
        eph     = np.array(hs)       # (T, 200)
        epdlogp = np.array(dlogps)   # (T,)
        epr     = np.array(rewards)  # (T,)

        xs, hs, dlogps, rewards = [], [], [], []

        # Descontar recompensas → (T,)
        discounted_epr = discount_rewards(epr)

        # Modular gradiente por recompensa — ambos (T,)
        epdlogp *= discounted_epr    # (T,) *= (T,)  ✅

        # ── Backpropagation ───────────────
        # dW2: gradiente de W2 (200,)
        dW2 = np.dot(eph.T, epdlogp)          # (200, T) · (T,) = (200,)

        # dh: gradiente hacia capa oculta (T, 200)
        dh  = np.outer(epdlogp, model['W2'])  # (T,) ⊗ (200,) = (T, 200)
        dh[eph <= 0] = 0                      # backprop ReLU

        # dW1: gradiente de W1 (200, 6400)
        dW1 = np.dot(dh.T, epx)               # (200, T) · (T, 6400) = (200, 6400)

        grad_buffer['W1'] += dW1
        grad_buffer['W2'] += dW2

        # Actualizar pesos cada batch_size episodios
        if episode_number % batch_size == 0:
            for k, v in model.items():
                g = grad_buffer[k]
                rmsprop_cache[k] = (decay_rate * rmsprop_cache[k]
                                    + (1 - decay_rate) * g ** 2)
                model[k] += learning_rate * g / (np.sqrt(rmsprop_cache[k]) + 1e-5)
                grad_buffer[k] = np.zeros_like(v)

            pickle.dump(model, open('pong_checkpoint.p', 'wb'))

        # Estadísticas
        running_reward = reward_sum if running_reward is None \
                         else running_reward * 0.99 + reward_sum * 0.01
        # reward_history.append(running_reward)
        reward_history.append(reward_sum)

        print(f"Episodio {episode_number:4d} | "
              f"Recompensa: {reward_sum:+6.1f} | "
              f"Recompensa media: {running_reward:+6.2f}")

        reward_sum = 0.0
        observation, _ = env.reset()
        prev_frame = None

env.close()
print("\n✅ Entrenamiento finalizado!")


# ─────────────────────────────────────────
#  Gráfico de evolución de recompensas
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# Gráfico 1: recompensa real por episodio
axes[0].bar(range(len(reward_history)), reward_history,
            color='steelblue', alpha=0.7)
axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Equilibrio')
axes[0].set_title("Recompensa real por episodio — Pong")
axes[0].set_xlabel("Episodio")
axes[0].set_ylabel("Recompensa")
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.4)

# Gráfico 2: media móvil
window = 5
if len(reward_history) >= window:
    moving_avg = np.convolve(reward_history,
                             np.ones(window)/window, mode='valid')
    axes[1].plot(range(window - 1, len(reward_history)),
                 moving_avg, color='orange', linewidth=2, label=f'Media móvil ({window} ep)')
    axes[1].axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Equilibrio')
    axes[1].set_title("Tendencia — Media móvil")
    axes[1].set_xlabel("Episodio")
    axes[1].set_ylabel("Recompensa media")
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig("recompensa_pong.png", dpi=120)
plt.show()
print("📊 Gráfico guardado como 'recompensa_pong.png'")