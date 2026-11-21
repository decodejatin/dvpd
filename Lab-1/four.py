import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("WeatherData.csv")

relevent_columns = df[["datetime_utc"," _tempm"]]

relevent_columns["datetime_utc"] = pd.to_datetime(relevent_columns["datetime_utc"])

print(relevent_columns.head())

extremely_hot = 40
extremely_cold = 5

extreme_days = relevent_columns[(relevent_columns[" _tempm"]>= extremely_hot) |
                                (relevent_columns[" _tempm"]<= extremely_cold)
                                 ]

print(extreme_days.head())

plt.figure(figsize=(10,6))
plt.scatter(
    extreme_days["datetime_utc"],
    extreme_days[" _tempm"],
    color="red",
    s=20
)
plt.title("Extreme Temperature Days in Delhi")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.grid(True)
plt.show()

extreme_days.to_csv("extreme_days.csv", index=False)
