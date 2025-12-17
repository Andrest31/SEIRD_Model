import pandas as pd
from run import run_once

# набор размеров популяции
N_list = [1000, 2500, 5000, 7500, 10000, 12000]

mesa_rows = []

for N in N_list:
    print(f"\n=== Mesa | N = {N} ===")
    _, metrics = run_once(
        N=N,
        T=200,
        prefix=f"mesa_N{N}",
        seed=42,
    )
    mesa_rows.append(metrics)

df_mesa = pd.DataFrame(mesa_rows)
df_mesa.to_csv("mesa_scaling.csv", index=False)

print("\nMesa scaling experiment finished.")
