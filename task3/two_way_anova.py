from pathlib import Path
import pandas as pd

from scipy import stats

from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

import matplotlib.pyplot as plt
from statsmodels.graphics.factorplots import interaction_plot

root = Path(__file__).resolve().parent.parent

df = pd.read_csv(root / "data" / "penguins.csv")

df = df[["species", "sex", "body_mass_g"]]
df = df.dropna()

print("Количество наблюдений:", len(df))

print("\nКоличество наблюдений в каждой группе:")
print(df.groupby(["species", "sex"]).size())

print("\nСредняя масса в каждой группе:")
print(df.groupby(["species", "sex"])["body_mass_g"].mean())


model = ols(
    "body_mass_g ~ C(species) * C(sex)",
    data=df
).fit()

result = anova_lm(model, typ=2)

print("\nРезультаты двухфакторного ANOVA:")
print(result)

print("\nПроверка статистической значимости:")

for factor in result.index:
    if factor == "Residual":
        continue

    p_value = result.loc[factor, "PR(>F)"]

    if p_value < 0.05:
        print(factor, "- статистически значим")
    else:
        print(factor, "- статистически незначим")

print("\nПроверка нормальности остатков:")

statistic, p = stats.shapiro(model.resid)

print("Статистика:", statistic)
print("p-value:", p)

print("\nПроверка равенства дисперсий:")

groups = []

for name, group in df.groupby(["species", "sex"]):
    groups.append(group["body_mass_g"])

statistic, p = stats.levene(*groups)

print("Статистика:", statistic)
print("p-value:", p)

interaction_plot(
    df["species"],
    df["sex"],
    df["body_mass_g"],
    markers=["o", "s"]
)

plt.savefig(root / "task3" / "interaction.png", dpi=300)
plt.xlabel("Species")
plt.ylabel("Mean body mass (g)")
plt.title("Interaction of species and sex")
plt.tight_layout()
plt.show()