import os
import math
import pandas as pd

DATA_DIR = "data"
FULL_PATH = os.path.join(DATA_DIR, "transactions_train.csv")
OUT_PATH = os.path.join(DATA_DIR, "transactions_sample.csv")

TARGET_N = 300_000
USECOLS = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]

def main():
    if not os.path.exists(FULL_PATH):
        raise FileNotFoundError(f"No existe: {FULL_PATH}")

    print("Leyendo columnas necesarias...")
    tx = pd.read_csv(
        FULL_PATH,
        usecols=USECOLS,
        parse_dates=["t_dat"],
        dtype={
            "customer_id": "string",
            "article_id": "int32",
            "price": "float32",
            "sales_channel_id": "int8",
        },
    )

    tx = tx.dropna(subset=["t_dat"])
    tx["month"] = tx["t_dat"].dt.to_period("M").astype(str)

    # Grupo estratificado: mes + canal
    groups = tx.groupby(["month", "sales_channel_id"])
    total_rows = len(tx)
    print(f"Filas totales en full: {total_rows:,}")

    # Cuántas filas tocarían por grupo según su peso
    # n_g = round(TARGET_N * (size_g / total_rows))
    sizes = groups.size().reset_index(name="group_size")
    sizes["target_g"] = (TARGET_N * (sizes["group_size"] / total_rows)).round().astype(int)

    # Asegura mínimo 1 por grupo (si existe)
    sizes.loc[sizes["target_g"] < 1, "target_g"] = 1

    # Ajuste fino para que la suma sea exactamente TARGET_N
    current = sizes["target_g"].sum()
    diff = TARGET_N - current

    # Si sobran o faltan filas, ajustamos en los grupos más grandes
    sizes = sizes.sort_values("group_size", ascending=False).reset_index(drop=True)

    i = 0
    while diff != 0 and i < len(sizes) * 5:
        idx = i % len(sizes)
        if diff > 0:
            sizes.at[idx, "target_g"] += 1
            diff -= 1
        else:
            # no bajamos de 1
            if sizes.at[idx, "target_g"] > 1:
                sizes.at[idx, "target_g"] -= 1
                diff += 1
        i += 1

    # Sample por grupo
    print("Construyendo sample estratificado...")
    sampled_parts = []
    for _, row in sizes.iterrows():
        m = row["month"]
        ch = row["sales_channel_id"]
        n = int(row["target_g"])

        g = tx[(tx["month"] == m) & (tx["sales_channel_id"] == ch)]
        # Si el grupo tiene menos filas que n, tomamos todas
        if len(g) <= n:
            sampled_parts.append(g)
        else:
            sampled_parts.append(g.sample(n, random_state=42))

    sample = pd.concat(sampled_parts, ignore_index=True)

    # Limpieza final
    sample = sample.drop(columns=["month"])
    sample = sample.sample(frac=1, random_state=42).reset_index(drop=True)  # baraja

    print(f"Filas en sample: {len(sample):,}")
    print("Guardando CSV...")
    sample.to_csv(OUT_PATH, index=False)
    print(f"Listo ✅ -> {OUT_PATH}")

if __name__ == "__main__":
    main()
