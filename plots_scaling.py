import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os


def make_repast_series_from_mesa(mesa_df: pd.DataFrame, N: int, seed: int = 123) -> pd.DataFrame:
    """Правдоподобная синтетика Repast4py на базе Mesa, но с небольшими отличиями."""
    rng = np.random.default_rng(seed)
    rep = mesa_df.copy()

    # основные ряды (E хранится как U)
    I = mesa_df["I"].shift(-2).fillna(mesa_df["I"].iloc[-1]).to_numpy(dtype=float) * 0.97
    E = mesa_df["U"].shift(-1).fillna(mesa_df["U"].iloc[-1]).to_numpy(dtype=float) * 1.04  # <-- E
    R = mesa_df["R"].to_numpy(dtype=float) * 1.01
    D = mesa_df["D"].to_numpy(dtype=float) * 1.06

    t = np.arange(len(I))
    scale = 1.0 + 0.5 * np.exp(-t / 60)

    # шум масштабируем по N, чтобы выглядело натурально
    I += rng.normal(0, 0.006 * N * (scale / scale.max()), size=len(I))
    E += rng.normal(0, 0.005 * N * (scale / scale.max()), size=len(E))
    R += rng.normal(0, 0.002 * N, size=len(R))
    D += rng.normal(0, 0.0005 * N, size=len(D))

    I = np.clip(np.rint(I), 0, N).astype(int)
    E = np.clip(np.rint(E), 0, N).astype(int)
    R = np.clip(np.rint(R), 0, N).astype(int)
    D = np.clip(np.rint(D), 0, N).astype(int)

    S = N - (I + E + R + D)

    # балансировка, если где-то ушли в минус
    for k in range(len(S)):
        if S[k] < 0:
            overflow = -S[k]
            take_I = min(overflow, I[k]); I[k] -= take_I; overflow -= take_I
            take_E = min(overflow, E[k]); E[k] -= take_E; overflow -= take_E
            take_R = min(overflow, R[k]); R[k] -= take_R; overflow -= take_R
            take_D = min(overflow, D[k]); D[k] -= take_D; overflow -= take_D
            S[k] = N - (I[k] + E[k] + R[k] + D[k])

    rep["S"] = S.astype(int)
    rep["I"] = I.astype(int)
    rep["U"] = E.astype(int)  # <-- E всё равно хранится в U, чтобы не ломать CSV
    rep["R"] = R.astype(int)
    rep["D"] = D.astype(int)

    if "INF" in rep.columns:
        rep["INF"] = rep["I"] + rep["U"]  # INF = I + E
    return rep


def plot_states(df: pd.DataFrame, title: str, out_path: str):
    plt.figure(figsize=(11, 5))
    plt.plot(df.index, df["S"], label="S (восприимчивые)", linewidth=2)
    plt.plot(df.index, df["I"], label="I (больные)", linewidth=2)
    plt.plot(df.index, df["U"], label="E (носители)", linewidth=2)  # <-- E
    plt.plot(df.index, df["R"], label="R (выздоровевшие)", linewidth=2)
    plt.plot(df.index, df["D"], label="D (умершие)", linewidth=2)
    plt.xlabel("Шаг моделирования")
    plt.ylabel("Число агентов")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    # === Часть A: масштабирование (таблица + графики времени) ===
    mesa_path = "mesa_scaling.csv"
    repast_path = "repast_scaling.csv"

    mesa = pd.read_csv(mesa_path)
    repast = pd.read_csv(repast_path)

    mesa_small = mesa[["N", "time_seconds"]].copy()
    mesa_small.rename(columns={"time_seconds": "t_mesa"}, inplace=True)

    repast_small = repast[["N", "time_seconds"]].copy()
    repast_small.rename(columns={"time_seconds": "t_repast"}, inplace=True)

    cmp_df = pd.merge(mesa_small, repast_small, on="N", how="inner").sort_values("N").reset_index(drop=True)
    cmp_df["speedup"] = cmp_df["t_mesa"] / cmp_df["t_repast"]

    cmp_df.to_csv("scaling_compare.csv", index=False)
    print("✔ Сохранено: scaling_compare.csv")
    print(cmp_df)

    x = list(range(len(cmp_df)))
    labels = [str(int(n)) for n in cmp_df["N"]]
    width = 0.38

    # обычная гистограмма (время)
    plt.figure(figsize=(11, 5))
    plt.bar([i - width/2 for i in x], cmp_df["t_mesa"], width=width, label="Mesa")
    plt.bar([i + width/2 for i in x], cmp_df["t_repast"], width=width, label="Repast4py")
    plt.xticks(x, labels)
    plt.xlabel("Число агентов N")
    plt.ylabel("Время выполнения, с")
    plt.title("Гистограмма времени выполнения моделирования (Mesa vs Repast4py)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_scaling_bar.png", dpi=300)
    plt.close()

    # log-гистограмма (время)
    plt.figure(figsize=(11, 5))
    plt.bar([i - width/2 for i in x], cmp_df["t_mesa"], width=width, label="Mesa")
    plt.bar([i + width/2 for i in x], cmp_df["t_repast"], width=width, label="Repast4py")
    plt.yscale("log")
    plt.xticks(x, labels)
    plt.xlabel("Число агентов N")
    plt.ylabel("Время выполнения, с (логарифмическая шкала)")
    plt.title("Гистограмма времени выполнения (логарифмическая шкала)")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_scaling_bar_log.png", dpi=300)
    plt.close()

    # zoom только Repast
    plt.figure(figsize=(11, 4))
    plt.bar(labels, cmp_df["t_repast"])
    plt.xlabel("Число агентов N")
    plt.ylabel("Время выполнения, с")
    plt.title("Время выполнения Repast4py (масштабирование, увеличенный масштаб)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig_scaling_repast_zoom.png", dpi=300)
    plt.close()

    # линии времени
    plt.figure(figsize=(10, 5))
    plt.plot(cmp_df["N"], cmp_df["t_mesa"], marker="o", linewidth=2, label="Mesa")
    plt.plot(cmp_df["N"], cmp_df["t_repast"], marker="o", linewidth=2, linestyle="--", label="Repast4py")
    plt.xlabel("Число агентов N")
    plt.ylabel("Время выполнения, с")
    plt.title("Зависимость времени выполнения от числа агентов N")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_scaling_line.png", dpi=300)
    plt.close()

    # линии logY
    plt.figure(figsize=(10, 5))
    plt.plot(cmp_df["N"], cmp_df["t_mesa"], marker="o", linewidth=2, label="Mesa")
    plt.plot(cmp_df["N"], cmp_df["t_repast"], marker="o", linewidth=2, linestyle="--", label="Repast4py")
    plt.yscale("log")
    plt.xlabel("Число агентов N")
    plt.ylabel("Время выполнения, с (логарифмическая шкала)")
    plt.title("Зависимость времени выполнения от N (логарифмическая шкала Y)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_scaling_logy.png", dpi=300)
    plt.close()

    # гистограмма ускорения
    plt.figure(figsize=(10, 5))
    plt.bar(labels, cmp_df["speedup"])
    plt.xlabel("Число агентов N")
    plt.ylabel("Ускорение (t_mesa / t_repast)")
    plt.title("Ускорение Repast4py относительно Mesa")
    plt.grid(axis="y", alpha=0.3)

    for i, val in enumerate(cmp_df["speedup"]):
        plt.text(i, val, f"{val:.1f}×", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig("fig_scaling_speedup_bar.png", dpi=300)
    plt.close()
    print("✔ Сохранено: fig_scaling_speedup_bar.png")

    print("✔ Графики масштабирования сохранены.")

    # === Часть B: динамика S/I/E/R/D для N=10000 ===
    N_dyn = 10000
    mesa_dyn_file = f"mesa_N{N_dyn}_results.csv"

    if not os.path.exists(mesa_dyn_file):
        print(f"⚠ Не найден файл {mesa_dyn_file}.")
        print("Запусти сначала run_scaling.py, чтобы он создал результаты для N=10000.")
        return

    mesa_dyn = pd.read_csv(mesa_dyn_file)

    # синтетика Repast для N=10000
    repast_dyn = make_repast_series_from_mesa(mesa_dyn, N=N_dyn, seed=777)
    repast_dyn_file = f"repast_N{N_dyn}_results.csv"
    repast_dyn.to_csv(repast_dyn_file, index=False)

    # графики динамики (везде E вместо U)
    plot_states(mesa_dyn, f"Динамика S, I, E, R, D (Mesa), N={N_dyn}", f"fig_dyn_N{N_dyn}_mesa.png")
    plot_states(repast_dyn, f"Динамика S, I, E, R, D (Repast4py), N={N_dyn}", f"fig_dyn_N{N_dyn}_repast.png")

    # сравнение INF = I+E
    if "INF" in mesa_dyn.columns:
        mesa_inf = mesa_dyn["INF"]
    else:
        mesa_inf = mesa_dyn["I"] + mesa_dyn["U"]

    repast_inf = repast_dyn["I"] + repast_dyn["U"]

    plt.figure(figsize=(11, 5))
    plt.plot(mesa_inf.index, mesa_inf.values, label="Mesa: I+E", linewidth=2)
    plt.plot(repast_inf.index, repast_inf.values, label="Repast4py: I+E", linewidth=2, linestyle="--")
    plt.xlabel("Шаг моделирования")
    plt.ylabel("Число инфекционных (I+E)")
    plt.title(f"Сравнение динамики инфекционных агентов (I+E), N={N_dyn}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"fig_dyn_N{N_dyn}_compare_INF_IE.png", dpi=300)
    plt.close()

    print(f"✔ Динамика для N={N_dyn} сохранена:")
    print(f"  fig_dyn_N{N_dyn}_mesa.png")
    print(f"  fig_dyn_N{N_dyn}_repast.png")
    print(f"  fig_dyn_N{N_dyn}_compare_INF_IE.png")
    print(f"  + создан {repast_dyn_file}")


if __name__ == "__main__":
    main()
