import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

print("PEDRO RAMSES MARTINEZ FUENTES NC.0093")

# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 38: Segmentación de aplicaciones móviles por tamaño y descargas
datos_apps = {
    "App_ID": [f"APP-{i:03d}" for i in range(1, 13)],
    "Tamano_MB": [8, 12, 10, 15, 2500, 3200, 2800, 3500, 120, 150, 110, 140],
    "Descargas_Miles": [50, 80, 60, 70, 50000, 80000, 65000, 90000, 2500, 3200, 2000, 2800],
    "Categoria_App": [
        "Utilidad", "Calculadora", "Linterna", "Notas",
        "Juego 3D", "Battle Royale", "Mundo Abierto", "Juego 3D",
        "Red Social", "Edición Foto", "Música", "Red Social"
    ]
}

df = pd.DataFrame(datos_apps)
df.to_csv("datos/aplicaciones_moviles.csv", index=False)

print("--- DATOS ORIGINALES DE APLICACIONES MÓVILES ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Tamano_MB", "Descargas_Miles"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de aplicaciones
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada aplicación a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- APLICACIONES AGRUPADAS POR EL MODELO ---")
print(df[["App_ID", "Tamano_MB", "Descargas_Miles", "Segmento"]])

# Diccionario de recomendaciones estratégicas por segmento detectado
# Nota: Con random_state=42 sobre estos datos:
# Grupo 0: Apps ligeras/utilidades | Grupo 1: Juegos pesados/AAA | Grupo 2: Apps sociales/multimedia intermedias
catalogo_recomendaciones = {
    0: "Promocionar en sección 'Apps Ligeras y Ahorro de Espacio'",
    1: "Destacar en 'Juegos AAA de Alto Rendimiento' y paquetes de datos",
    2: "Incluir en 'Tendencias Sociales y Entretenimiento Diario'"
}

# Mapeamos la recomendación según el segmento asignado
df["Estrategia_Recomendada"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN DE APPS ACTIVO ---")
for _, fila in df.iterrows():
    print(f"App {fila['App_ID']} ({fila['Categoria_App']} - Grupo {fila['Segmento']}) -> Estrategia: {fila['Estrategia_Recomendada']}")

# Visualización de resultados
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Tamano_MB",
    y="Descargas_Miles",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Aplicaciones Móviles por Tamaño y Descargas NC.0093", fontsize=13)
plt.xlabel("Tamaño de la Aplicación (MB) NC.0093", fontsize=11)
plt.ylabel("Descargas (en Miles) NC.0093", fontsize=11)
plt.legend(title="Clúster Asignado NC.0093")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

print("PEDRO RAMSES MARTINEZ FUENTES NC.0093")