from pathlib import Path

import pandas as pd
from scipy import stats

root = Path(__file__).resolve().parent.parent
df = pd.read_csv(root / "data" / "penguins.csv")

df = df[["species", "body_mass_g"]]
df = df.dropna()

species = df["species"].unique()
groups = []

for name in species:
    group = df[df["species"] == name]["body_mass_g"]
    groups.append(group)

    print("Вид:", name)
    print("Количество:", len(group))
    print("Средняя масса:", round(group.mean(), 2))
    print()

# Самостоятельная реализация однофакторного ANOVA
n = len(df)
k = len(groups)

total_mean = df["body_mass_g"].mean()

ss_between = 0
ss_within = 0

for group in groups:
    group_mean = group.mean()

    ss_between += len(group) * (group_mean - total_mean) ** 2

    for value in group:
        ss_within += (value - group_mean) ** 2

df_between = k - 1
df_within = n - k

ms_between = ss_between / df_between
ms_within = ss_within / df_within

f_statistic = ms_between / ms_within
p_value = stats.f.sf(f_statistic, df_between, df_within)

print("Межгрупповая сумма квадратов:", ss_between)
print("Внутригрупповая сумма квадратов:", ss_within)
print("F-статистика:", f_statistic)
print("p-value:", p_value)

if p_value < 0.05:
    print("Нулевая гипотеза отвергается")
else:
    print("Нет оснований отвергать нулевую гипотезу")

# Сравнение с готовой реализацией
print("\nПроверка через scipy:")

f_scipy, p_scipy = stats.f_oneway(*groups)

print("F-статистика:", f_scipy)
print("p-value:", p_scipy)
print("Разница F-статистик:", abs(f_statistic - f_scipy))

# Проверка нормальности остатков
print("\nПроверка нормальности:")

for i in range(len(groups)):
    group = groups[i]
    residuals = group - group.mean()

    statistic, p = stats.shapiro(residuals)

    print(species[i])
    print("Статистика:", statistic)
    print("p-value:", p)

    if p < 0.05:
        print("Гипотеза нормальности отвергается")
    else:
        print("Нет оснований отвергать нормальность")

# Проверка равенства дисперсий
print("\nПроверка равенства дисперсий:")

statistic, p = stats.levene(*groups)

print("Статистика:", statistic)
print("p-value:", p)

if p < 0.05:
    print("Гипотеза равенства дисперсий отвергается")
else:
    print("Нет оснований отвергать равенство дисперсий")

# Независимость зависит от способа сбора данных.
print("\nНезависимость наблюдений:")
print("Принята как допущение, не доказанное по данным.")
