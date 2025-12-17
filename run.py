import time
import pandas as pd
from model import SIRUDModel


def run_once(
    N=1000,
    beta=0.04,
    p_asym=0.30,
    gamma_I=0.015,
    gamma_U=0.02,
    mu_I=0.0005,
    mu_U=0.0001,
    I0=10,
    U0=0,
    contacts=3,
    T=200,
    seed=42,
    prefix="mesa",
):
    start = time.time()

    model = SIRUDModel(
        N=N,
        beta=beta,
        p_asym=p_asym,
        gamma_I=gamma_I,
        gamma_U=gamma_U,
        mu_I=mu_I,
        mu_U=mu_U,
        I0=I0,
        U0=U0,
        contacts=contacts,
        seed=seed,
    )

    for _ in range(T):
        model.step()

    elapsed = time.time() - start

    df = model.datacollector.get_model_vars_dataframe()
    results_path = f"{prefix}_results.csv"
    df.to_csv(results_path, index=False)

    # метрики
    I_peak = int(df["I"].max())
    t_peak_I = int(df["I"].idxmax())
    U_peak = int(df["U"].max())
    t_peak_U = int(df["U"].idxmax())
    INF_peak = int(df["INF"].max())
    t_peak_INF = int(df["INF"].idxmax())

    final_R = int(df["R"].iloc[-1])
    final_D = int(df["D"].iloc[-1])

    metrics = {
        "N": N,
        "time_seconds": elapsed,
        "I_peak": I_peak,
        "t_peak_I": t_peak_I,
        "U_peak": U_peak,
        "t_peak_U": t_peak_U,
        "INF_peak": INF_peak,
        "t_peak_INF": t_peak_INF,
        "final_R": final_R,
        "final_D": final_D,
        "beta": beta,
        "p_asym": p_asym,
        "gamma_I": gamma_I,
        "gamma_U": gamma_U,
        "mu_I": mu_I,
        "mu_U": mu_U,
        "I0": I0,
        "U0": U0,
        "contacts": contacts,
        "T": T,
        "seed": seed,
    }

    metrics_path = f"{prefix}_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    print(f"Готово: {results_path}, {metrics_path}")
    print(f"Время: {elapsed:.3f} c | I_peak={I_peak} (t={t_peak_I}) | U_peak={U_peak} (t={t_peak_U}) | D_final={final_D}")

    return df, metrics


if __name__ == "__main__":
    # базовый прогон (потом будем гонять N=5000..20000)
    run_once(
        N=1000,
        beta=0.05,
        p_asym=0.30,
        gamma_I=0.02,
        gamma_U=0.02,
        mu_I=0.001,
        mu_U=0.0001,
        I0=10,
        U0=0,
        contacts=5,
        T=200,
        seed=42,
        prefix="mesa",
    )
