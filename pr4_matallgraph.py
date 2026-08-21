import pandas as pd
import matplotlib.pyplot as plt

# Read CSV file
df = pd.read_csv("india_climate.csv")

# Create Figure
plt.figure(figsize=(18, 10))
plt.suptitle("India Climate Data Analysis", fontsize=18, fontweight="bold")

# ------------------- 1. Line Graph -------------------
plt.subplot(2, 3, 1)
plt.plot(df["region"], df["avg_temp_c"],
         color="blue", marker="o", linewidth=2)
plt.title("Average Temperature by Region")
plt.xlabel("Region")
plt.ylabel("Avg Temp (°C)")
plt.xticks(rotation=45)

# ------------------- 2. Line Graph -------------------
plt.subplot(2, 3, 2)
plt.plot(df["state"], df["avg_temp_c"],
         color="green", marker="s", linewidth=2)
plt.title("Average Temperature by State")
plt.xlabel("State")
plt.ylabel("Avg Temp (°C)")
plt.xticks(rotation=90)

# ------------------- 3. Histogram -------------------
plt.subplot(2, 3, 3)
plt.hist(df["max_temp_c"],
         bins=10,
         color="orange",
         edgecolor="black")
plt.title("Maximum Temperature Distribution")
plt.xlabel("Max Temperature (°C)")
plt.ylabel("Frequency")

# ------------------- 4. Bar Graph -------------------
plt.subplot(2, 3, 4)
plt.bar(df["region"],
        df["wind_speed_kmh"],
        color="purple")
plt.title("Wind Speed by Region")
plt.xlabel("Region")
plt.ylabel("Wind Speed (km/h)")
plt.xticks(rotation=45)

# ------------------- 5. Pie Chart -------------------
plt.subplot(2, 3, 5)

pie_data = df["el_nino_flag"].value_counts()

plt.pie(
    pie_data,
    labels=pie_data.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=["#66b3ff", "#ff9999"],
    shadow=True
)
plt.title("El Niño Flag Distribution")

# ------------------- 6. Scatter Plot -------------------
plt.subplot(2, 3, 6)
plt.scatter(
    df["avg_temp_c"],
    df["wind_speed_kmh"],
    color="red"
)
plt.title("Temperature vs Wind Speed")
plt.xlabel("Avg Temp (°C)")
plt.ylabel("Wind Speed (km/h)")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()