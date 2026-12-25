from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson


def fit_ols_manual(X: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict:
    """Самостоятельная реализация МНК для множественной линейной регрессии."""
    n, k = X.shape
    p = k - 1  # число предикторов без свободного коэффициента

    # Оценка параметров из нормальных уравнений: (X^T X) beta = X^T y
    xtx = X.T @ X
    xtx_inv = np.linalg.inv(xtx)
    beta_hat = np.linalg.solve(xtx, X.T @ y)

    y_hat = X @ beta_hat
    residuals = y - y_hat

    # Суммы квадратов
    rss = float(residuals @ residuals)
    tss = float(np.sum((y - np.mean(y)) ** 2))
    ess = float(np.sum((y_hat - np.mean(y)) ** 2))

    # Степени свободы
    df_model = p
    df_resid = n - k

    # Несмещённая оценка остаточной дисперсии и стандартная ошибка регрессии
    sigma2_hat = rss / df_resid
    sigma_hat = float(np.sqrt(sigma2_hat))

    # Коэффициент детерминации (обычный и скорректированный)
    r2 = 1.0 - rss / tss
    r2_adj = 1.0 - (rss / df_resid) / (tss / (n - 1))

    # Ковариационная матрица и стандартные ошибки оценок коэффициентов
    cov_beta = sigma2_hat * xtx_inv
    se_beta = np.sqrt(np.diag(cov_beta))

    # t-статистики и p-value для каждого коэффициента (H0: beta_j = 0)
    t_stats = beta_hat / se_beta
    t_pvalues = 2.0 * stats.t.sf(np.abs(t_stats), df=df_resid)

    # Доверительные интервалы уровня (1 - alpha) для коэффициентов
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_resid))
    ci_beta = np.column_stack([beta_hat - t_crit * se_beta, beta_hat + t_crit * se_beta])

    # Доверительный интервал уровня (1 - alpha) для остаточной дисперсии sigma^2
    # RSS / sigma^2 ~ chi2(n - k)
    chi2_low = float(stats.chi2.ppf(alpha / 2.0, df=df_resid))
    chi2_high = float(stats.chi2.ppf(1.0 - alpha / 2.0, df=df_resid))
    ci_sigma2 = (rss / chi2_high, rss / chi2_low)

    # F-тест значимости модели в целом (H0: beta_1 = ... = beta_p = 0)
    f_stat = (ess / df_model) / (rss / df_resid)
    f_pvalue = float(stats.f.sf(f_stat, df_model, df_resid))

    return {
        "n": n,
        "p": p,
        "k": k,
        "df_model": df_model,
        "df_resid": df_resid,
        "beta_hat": beta_hat,
        "y_hat": y_hat,
        "residuals": residuals,
        "rss": rss,
        "ess": ess,
        "tss": tss,
        "sigma2_hat": sigma2_hat,
        "sigma_hat": sigma_hat,
        "r2": r2,
        "r2_adj": r2_adj,
        "se_beta": se_beta,
        "t_stats": t_stats,
        "t_pvalues": t_pvalues,
        "ci_beta": ci_beta,
        "ci_sigma2": ci_sigma2,
        "f_stat": f_stat,
        "f_pvalue": f_pvalue,
        "xtx_inv": xtx_inv,
    }


def plot_diagnostics(
    y_hat: np.ndarray,
    residuals: np.ndarray,
    sigma_hat: float,
    output_path: Path,
) -> None:
    """Строит и сохраняет диагностические графики остатков линейной регрессии."""
    std_residuals = residuals / sigma_hat

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Residuals vs Fitted (линейность и гомоскедастичность)
    ax = axes[0, 0]
    ax.scatter(y_hat, residuals, alpha=0.65, edgecolors="white", linewidth=0.5)
    ax.axhline(0, color="crimson", linestyle="--", linewidth=1.2)
    order = np.argsort(y_hat)
    poly_coef = np.polyfit(y_hat, residuals, deg=2)
    ax.plot(
        y_hat[order],
        np.polyval(poly_coef, y_hat[order]),
        color="darkorange",
        linewidth=1.8,
        label="Квадратичный тренд",
    )
    ax.set_title("Остатки против предсказанных значений")
    ax.set_xlabel("Предсказанная масса тела, г")
    ax.set_ylabel("Остатки, г")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)

    # 2. Q-Q plot остатков (нормальность)
    ax = axes[0, 1]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("Q-Q график остатков")
    ax.set_xlabel("Теоретические квантили N(0, 1)")
    ax.set_ylabel("Выборочные квантили остатков, г")
    ax.grid(alpha=0.25)

    # 3. Гистограмма остатков с нормальной плотностью
    ax = axes[1, 0]
    ax.hist(residuals, bins=22, density=True, alpha=0.65, edgecolor="white")
    grid = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(
        grid,
        stats.norm.pdf(grid, loc=0.0, scale=sigma_hat),
        color="crimson",
        linewidth=2.0,
        label=f"N(0, {sigma_hat:.1f}²)",
    )
    ax.set_title("Распределение остатков")
    ax.set_xlabel("Остатки, г")
    ax.set_ylabel("Плотность")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)

    # 4. Scale-Location plot (гомоскедастичность)
    ax = axes[1, 1]
    sqrt_abs_std = np.sqrt(np.abs(std_residuals))
    ax.scatter(y_hat, sqrt_abs_std, alpha=0.65, edgecolors="white", linewidth=0.5)
    lin_coef = np.polyfit(y_hat, sqrt_abs_std, deg=1)
    ax.plot(
        y_hat[order],
        np.polyval(lin_coef, y_hat[order]),
        color="crimson",
        linewidth=1.8,
        label="Линейный тренд",
    )
    ax.set_title("Scale-Location (проверка гомоскедастичности)")
    ax.set_xlabel("Предсказанная масса тела, г")
    ax.set_ylabel("sqrt(|стандартизованные остатки|)")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle("Диагностика остатков модели линейной регрессии (Palmer Penguins)", fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df_full = pd.read_csv(root / "data" / "penguins.csv")

    features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]
    target = "body_mass_g"
    alpha = 0.05

    df = df_full[features + [target]].dropna().reset_index(drop=True)
    df_meta = (
        df_full[features + [target, "species", "sex"]]
        .dropna(subset=features + [target])
        .reset_index(drop=True)
    )

    print(f"Количество наблюдений после удаления пропусков: {len(df)}")
    print("\nОписательная статистика переменных:")
    print(df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2))

    # Матрица признаков X (со столбцом единиц для свободного коэффициента) и вектор y
    X_raw = df[features].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(df)), X_raw])
    y = df[target].to_numpy(dtype=float)
    param_names = ["const"] + features

    # 1. Самостоятельная реализация линейной регрессии
    res = fit_ols_manual(X, y, alpha=alpha)

    print("\n=== Оценки коэффициентов, 95% доверительные интервалы и значимость ===")
    header = (
        f"{'Параметр':<20} {'Оценка':>12} {'SE':>10} {'t-стат.':>10} "
        f"{'p-value':>13} {'95% ДИ нижн.':>14} {'95% ДИ верхн.':>14} {'Значим (α=0.05)'}"
    )
    print(header)
    print("-" * len(header))
    for i, name in enumerate(param_names):
        sig = "Да" if res["t_pvalues"][i] < alpha else "Нет"
        print(
            f"{name:<20} {res['beta_hat'][i]:>12.4f} {res['se_beta'][i]:>10.4f} "
            f"{res['t_stats'][i]:>10.4f} {res['t_pvalues'][i]:>13.4e} "
            f"{res['ci_beta'][i, 0]:>14.4f} {res['ci_beta'][i, 1]:>14.4f} {sig}"
        )

    print("\n=== Оценка остаточной дисперсии, коэффициент детерминации и F-тест ===")
    print(f"RSS (остаточная сумма квадратов):       {res['rss']:.4f}")
    print(f"ESS (объяснённая сумма квадратов):      {res['ess']:.4f}")
    print(f"TSS (общая сумма квадратов):            {res['tss']:.4f}")
    print(f"Остаточная дисперсия (sigma^2_hat):     {res['sigma2_hat']:.4f}")
    print(f"Стандартная ошибка регрессии (sigma):   {res['sigma_hat']:.4f}")
    print(
        f"95% ДИ для остаточной дисперсии:        "
        f"[{res['ci_sigma2'][0]:.4f}, {res['ci_sigma2'][1]:.4f}]"
    )
    print(
        f"95% ДИ для sigma:                       "
        f"[{np.sqrt(res['ci_sigma2'][0]):.4f}, {np.sqrt(res['ci_sigma2'][1]):.4f}]"
    )
    print(f"Коэффициент детерминации (R^2):         {res['r2']:.6f}")
    print(f"Скорректированный R^2 (R^2_adj):        {res['r2_adj']:.6f}")
    print(
        f"F-статистика модели в целом:            {res['f_stat']:.6f} "
        f"(df1={res['df_model']}, df2={res['df_resid']})"
    )
    print(f"p-value F-теста:                        {res['f_pvalue']:.6e}")
    if res["f_pvalue"] < alpha:
        print("Вывод по F-тесту: H0 отвергается, модель в целом статистически значима.")
    else:
        print("Вывод по F-тесту: нет оснований отвергать H0.")

    # 2. Сравнение с statsmodels
    sm_model = sm.OLS(y, X).fit()
    sm_ci = sm_model.conf_int(alpha=alpha)

    print("\n=== Сравнение с statsmodels.api.OLS ===")
    print(f"Макс. разница оценок beta:              {np.max(np.abs(res['beta_hat'] - sm_model.params)):.3e}")
    print(f"Макс. разница SE(beta):                 {np.max(np.abs(res['se_beta'] - sm_model.bse)):.3e}")
    print(f"Макс. разница t-статистик:              {np.max(np.abs(res['t_stats'] - sm_model.tvalues)):.3e}")
    print(f"Макс. разница p-value (t-тесты):        {np.max(np.abs(res['t_pvalues'] - sm_model.pvalues)):.3e}")
    print(f"Макс. разница границ 95% ДИ beta:       {np.max(np.abs(res['ci_beta'] - sm_ci)):.3e}")
    print(f"Разница остаточной дисперсии:           {abs(res['sigma2_hat'] - sm_model.mse_resid):.3e}")
    print(f"Разница R^2:                            {abs(res['r2'] - sm_model.rsquared):.3e}")
    print(f"Разница F-статистики:                   {abs(res['f_stat'] - sm_model.fvalue):.3e}")
    print(f"Разница p-value F-теста:                {abs(res['f_pvalue'] - sm_model.f_pvalue):.3e}")

    # 3. Проверка посылок теоремы Гаусса-Маркова и основной теоремы о линейной регрессии
    print("\n=== Проверка посылок теоремы Гаусса-Маркова ===")

    # 3.1. Полный ранг матрицы X / отсутствие строгой мультиколлинеарности
    rank_x = int(np.linalg.matrix_rank(X))
    cond_x = float(np.linalg.cond(X))
    print("\n1) Полный столбцовый ранг X (мультиколлинеарность):")
    print(f"   rank(X) = {rank_x} (число столбцов k = {res['k']})")
    print(f"   Число обусловленности cond(X) = {cond_x:.2f}")
    print("   Корреляционная матрица предикторов:")
    print(df[features].corr().round(4))
    print("   Фактор инфляции дисперсии (VIF):")
    for idx, feat in enumerate(features):
        vif = float(variance_inflation_factor(X, idx + 1))
        print(f"   - {feat:<20}: VIF = {vif:.4f}")

    # 3.2. Линейность и нулевое условное матожидание ошибок E[eps | X] = 0
    mean_resid = float(np.mean(res["residuals"]))
    max_orth = float(np.max(np.abs(X.T @ res["residuals"])))
    reset2 = linear_reset(sm_model, power=2, use_f=True)
    reset3 = linear_reset(sm_model, power=3, use_f=True)
    print("\n2) Линейность спецификации и E[ε | X] = 0:")
    print(f"   Среднее остатков: {mean_resid:.3e}")
    print(f"   Макс. |X^T e|:    {max_orth:.3e}")
    print(f"   Тест Рамсея RESET (power=2): F = {float(reset2.fvalue):.4f}, p-value = {float(reset2.pvalue):.4e}")
    print(f"   Тест Рамсея RESET (power=3): F = {float(reset3.fvalue):.4f}, p-value = {float(reset3.pvalue):.4e}")
    df_meta["residual"] = res["residuals"]
    print("   Средние остатки по видам (пропущенная переменная species):")
    print(df_meta.groupby("species")["residual"].agg(["count", "mean", "std"]).round(2))
    print("   Средние остатки по полу (пропущенная переменная sex):")
    print(df_meta.dropna(subset=["sex"]).groupby("sex")["residual"].agg(["count", "mean", "std"]).round(2))

    # 3.3. Гомоскедастичность ошибок
    bp_lm, bp_lmp, bp_f, bp_fp = het_breuschpagan(res["residuals"], X)
    white_lm, white_lmp, white_f, white_fp = het_white(res["residuals"], X)
    print("\n3) Гомоскедастичность ошибок Var(ε_i | X) = σ²:")
    print(f"   Критерий Бройша-Пагана: LM = {bp_lm:.4f}, p-value = {bp_lmp:.4f} (F = {bp_f:.4f}, p = {bp_fp:.4f})")
    print(f"   Критерий Уайта:         LM = {white_lm:.4f}, p-value = {white_lmp:.4f} (F = {white_f:.4f}, p = {white_fp:.4f})")

    # 3.4. Отсутствие автокорреляции (некоррелированность ошибок)
    dw_manual = float(
        np.sum(np.diff(res["residuals"]) ** 2) / np.sum(res["residuals"] ** 2)
    )
    dw_sm = float(durbin_watson(res["residuals"]))
    print("\n4) Отсутствие автокорреляции ошибок Cov(ε_i, ε_j | X) = 0:")
    print(f"   Статистика Дарбина-Уотсона (вручную):     {dw_manual:.6f}")
    print(f"   Статистика Дарбина-Уотсона (statsmodels): {dw_sm:.6f}")
    print("   Независимость наблюдений принята как допущение (с оговоркой о групповой структуре данных).")

    # 4. Дополнительная посылка основной теоремы о линейной регрессии: нормальность ошибок
    shapiro_stat, shapiro_p = stats.shapiro(res["residuals"])
    jb_stat, jb_p = stats.jarque_bera(res["residuals"])
    dag_stat, dag_p = stats.normaltest(res["residuals"])
    skewness = float(stats.skew(res["residuals"]))
    kurtosis_exc = float(stats.kurtosis(res["residuals"]))

    print("\n=== Дополнительная посылка основной теоремы: нормальность ошибок ===")
    print(f"   Критерий Шапиро-Уилка:        W  = {shapiro_stat:.6f}, p-value = {shapiro_p:.6f}")
    print(f"   Критерий Жарка-Бера:          JB = {jb_stat:.6f}, p-value = {jb_p:.6f}")
    print(f"   Критерий д'Агостино-Пирсона:  K2 = {dag_stat:.6f}, p-value = {dag_p:.6f}")
    print(f"   Асимметрия = {skewness:.4f}, эксцесс = {kurtosis_exc:.4f}")

    # 5. Сохранение диагностических графиков
    plot_path = root / "task1" / "diagnostics.png"
    plot_diagnostics(res["y_hat"], res["residuals"], res["sigma_hat"], plot_path)
    print(f"\nДиагностические графики сохранены в: {plot_path}")


if __name__ == "__main__":
    main()
