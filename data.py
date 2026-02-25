import numpy as np
import pandas as pd


def make_dataset(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Features ----
    size_m2 = rng.integers(30, 201, size=n)           # 30–200 m²
    num_rooms = rng.integers(1, 7, size=n)            # 1–6 Zimmer
    location_score = rng.integers(1, 11, size=n)      # 1–10
    age_of_building = rng.integers(0, 81, size=n)     # 0–80 Jahre

    renovated = rng.integers(0, 2, size=n)            # 0/1
    has_balcony = rng.integers(0, 2, size=n)          # 0/1
    has_garage = rng.integers(0, 2, size=n)           # 0/1
    has_parking = rng.integers(0, 2, size=n)          # 0/1

    # ---- Pricing params (Startwerte) ----
    price_per_m2 = 3200
    depreciation_eur_per_year = 1200
    renovation_bonus_per_m2 = 400
    balcony_bonus = 12000
    garage_bonus = 25000
    parking_bonus = 8000
    noise_pct = 0.15

    # ---- Price model (linear + factors + noise) ----
    base_price = size_m2 * price_per_m2

    location_factor = 0.85 + (location_score / 10) * 0.4

    price = (
        base_price * location_factor
        - age_of_building * depreciation_eur_per_year
        + renovated * (size_m2 * renovation_bonus_per_m2)
        + has_balcony * balcony_bonus
        + has_garage * garage_bonus
        + has_parking * parking_bonus
    )

    # Noise: +/- 15% of base_price
    noise = base_price * rng.uniform(-noise_pct, noise_pct, size=n)
    price = price + noise

    price = np.clip(price, 20000, None)

    df = pd.DataFrame({
        "size_m2": size_m2,
        "num_rooms": num_rooms,
        "location_score": location_score,
        "age_of_building": age_of_building,
        "renovated": renovated,
        "has_balcony": has_balcony,
        "has_garage": has_garage,
        "has_parking": has_parking,
        "price": price
    })

    return df


if __name__ == "__main__":
    df = make_dataset(10)
    print(df.head())
    print(df["price"].describe())