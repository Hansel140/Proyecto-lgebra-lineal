# Proyecto cadenas de markov.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# PASO 1: CONFIGURACIÓN DEL MODELO DE MARKOV

# Aquí se define el sistema. Una Cadena de Markov necesita dos cosas:
# 1. Un conjunto de `estados` posibles (Soleado, Nublado, Lluvioso).
# 2. Una `matriz de transición` (P) que nos dice la probabilidad   
# de pasar de un estado a otro en un solo paso de tiempo.


# Los estados posibles del sistema.
estados = ["Soleado", "Nublado", "Lluvioso"]

# La matriz de transición P.
# P[i, j] es la probabilidad de ir del estado `i` al estado `j`.
# Por ejemplo, P[0, 1] = 0.20 significa que hay un 20% de probabilidad
# de que mañana esté Nublado si hoy está Soleado.
# ¡Importante! Cada fila DEBE sumar 1, porque desde cualquier estado,
# es 100% seguro que pasaremos a alguno de los estados posibles.

P = np.array([
    # Hoy -> [Mañana Soleado, Mañana Nublado, Mañana Lluvioso]
    [0.70, 0.20, 0.10],   # Desde Soleado
    [0.30, 0.40, 0.30],   # Desde Nublado
    [0.20, 0.30, 0.50]    # Desde Lluvioso
])

# Vector de estado inicial.
# Representa la probabilidad de empezar en cada estado.
# Aquí, [1.0, 0.0, 0.0] significa que se tiene 100% de certeza
# de que el primer día es Soleado.

vector_inicial = np.array([1.0, 0.0, 0.0])


def evolucionar_probabilidades(P, vector_inicial, pasos):
    """
    Calcula cómo cambia el vector de probabilidad en cada paso.
    La magia está en la multiplicación matricial:
    vector_siguiente = vector_actual @ P
    """
    historial_prob = [vector_inicial]
    vector_actual = vector_inicial.copy()
    for _ in range(pasos):
        # Se multiplica el vector de probabilidad actual por la matriz de transición
        # para obtener el vector de probabilidad del siguiente día.
        vector_actual = vector_actual @ P
        historial_prob.append(vector_actual)
    return np.array(historial_prob)


def calcular_distribucion_estacionaria(P):
    """
    Encuentra la distribución de probabilidad de equilibrio (estacionaria).
    Este es el vector `v` tal que v * P = v.
    Matemáticamente, es el autovector de la matriz transpuesta P.T
    asociado al autovalor 1.
    """
    autovalores, autovectores = np.linalg.eig(P.T)
    # Busqueda para el autovalor más cercano a 1
    indice_estacionario = np.argmin(np.abs(autovalores - 1.0))
    # Se obtiene el autovector correspondiente
    vector_estacionario = np.real(autovectores[:, indice_estacionario])
    # Normalizacion del vector para que sus componentes sumen 1 (sea una probabilidad)
    vector_estacionario /= vector_estacionario.sum()
    return vector_estacionario


def simular_trayectoria(P, estado_inicial_idx, num_pasos):
    """
    Simula un camino aleatorio a través de los estados, como si viviéramos
    los días uno por uno según las probabilidades.
    """
    trayectoria = [estado_inicial_idx]
    estado_actual = estado_inicial_idx
    # generador de números aleatorios para tomar decisiones
    rng = np.random.default_rng()

    for _ in range(num_pasos - 1):
        prob_transicion = P[estado_actual]
        # Se elige el siguiente estado basado en las probabilidades de la fila actual
        siguiente_estado = rng.choice(len(estados), p=prob_transicion)
        trayectoria.append(siguiente_estado)
        estado_actual = siguiente_estado
    return trayectoria


if __name__ == "__main__":
    print("--- ANÁLISIS DE CADENA DE MARKOV: EJEMPLO DEL CLIMA ---")

    # Se muestra la configuración inicial para que quede clara.
    df_transicion = pd.DataFrame(P, index=estados, columns=estados)
    print("\nPASO 1: MATRIZ DE TRANSICIÓN (P)")
    print("Estas son las reglas del juego. P[fila, col] = P(ir de 'fila' a 'col')")
    print(df_transicion)

    # --- PASO 2: EVOLUCIÓN EN EL TIEMPO ---
    print("\nPASO 2: EVOLUCIÓN DE PROBABILIDADES")
    print(f"Empezando con una probabilidad de 100% en '{estados[np.argmax(vector_inicial)]}', vemos cómo cambian las probabilidades día a día.")
    pasos_a_evolucionar = 20
    historial = evolucionar_probabilidades(P, vector_inicial, pasos_a_evolucionar)
    df_historial = pd.DataFrame(historial, columns=estados)
    df_historial.index.name = "Día (t)"
    print(df_historial.head(6)) # 

    # --- PASO 3: DISTRIBUCIÓN ESTACIONARIA (EL EQUILIBRIO A LARGO PLAZO) ---
    print("\nPASO 3: DISTRIBUCIÓN ESTACIONARIA")
    print("Si dejamos que el sistema evolucione por mucho tiempo, ¿cuál es la probabilidad de encontrarlo en cada estado?")
    dist_estacionaria = calcular_distribucion_estacionaria(P)
    df_estacionaria = pd.Series(dist_estacionaria, index=estados, name="Probabilidad Estacionaria")
    print("A largo plazo, las probabilidades de cada estado serán:")
    print(df_estacionaria)

    # --- PASO 4: SIMULACIÓN DE UNA TRAYECTORIA REAL ---
    print("\nPASO 4: SIMULACIÓN DE UN CAMINO ALEATORIO")
    num_dias_simulacion = 10000
    print(f"Simulamos {num_dias_simulacion} días para ver qué tan a menudo ocurre cada clima.")
    estado_inicial_idx = 0 # Empiezo en Soleado
    trayectoria_simulada = simular_trayectoria(P, estado_inicial_idx, num_dias_simulacion)
    
    # Cuento cuántas veces se estuvo en cada estado
    conteo_estados = pd.Series(trayectoria_simulada).value_counts().sort_index()
    conteo_estados.index = [estados[i] for i in conteo_estados.index]
    
    # Se calcula la frecuencia relativa (para comparar con la teoría)
    frecuencia_simulada = conteo_estados / num_dias_simulacion
    print("Frecuencias observadas en la simulación:")
    print(frecuencia_simulada)


    # --- PASO 5: VISUALIZACIÓN DE RESULTADOS ---
    print("\nPASO 5: GENERANDO GRÁFICAS PARA ANÁLISIS VISUAL...")

    # Gráfica 1: Evolución de las probabilidades hacia el estado estacionario
    plt.style.use('seaborn-v0_8-whitegrid')
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    for i, estado in enumerate(estados):
        # Grafico la probabilidad de cada estado a lo largo del tiempo
        ax1.plot(df_historial.index, df_historial[estado], label=f'Prob({estado})', lw=2)
        ax1.axhline(y=dist_estacionaria[i], color='k', linestyle='--', alpha=0.7, lw=1.5,
                    label=f'Estacionaria ({estado})' if i == 0 else "") # Etiqueta solo una vez

    ax1.set_title('Evolución de las Probabilidades hacia el Equilibrio', fontsize=16)
    ax1.set_xlabel('Número de Días (Pasos de Tiempo)', fontsize=12)
    ax1.set_ylabel('Probabilidad', fontsize=12)
    ax1.legend()
    fig1.tight_layout()
    plt.savefig("grafica_evolucion_markov.png")
    print(" -> Gráfica 'grafica_evolucion_markov.png' guardada.")


    # Gráfica 2: Comparación de la simulación con la teoría
    df_comparacion = pd.DataFrame({
        'Frecuencia Simulada': frecuencia_simulada,
        'Probabilidad Teórica (Estacionaria)': dist_estacionaria
    }, index=estados)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    df_comparacion.plot(kind='bar', ax=ax2, rot=0) # rot=0 para etiquetas horizontales
    
    ax2.set_title(f'Comparación: Simulación ({num_dias_simulacion} días) vs. Teoría', fontsize=16)
    ax2.set_ylabel('Proporción / Probabilidad', fontsize=12)
    ax2.set_xlabel('Estado del Clima', fontsize=12)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    fig2.tight_layout()
    plt.savefig("grafica_comparacion_simulacion_markov.png")
    print(" -> Gráfica 'grafica_comparacion_simulacion_markov.png' guardada.")
    
    plt.show()

    print("\n--- ANÁLISIS FINALIZADO ---")