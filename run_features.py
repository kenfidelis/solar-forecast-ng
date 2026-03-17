import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.data.fetch_nasa_power import CITIES
from src.data.preprocess import load_city_data, DATA_DIR, PROCESSED_DIR
from src.features.engineering import engineer_features
from pathlib import Path
import pandas as pd

for city, info in CITIES.items():
    print(f"\n{'='*50}")
    print(f"Engineering features for {city}")
    print(f"{'='*50}")
    
    city_dir = PROCESSED_DIR / city
    
    for split in ["train", "test"]:
        df = pd.read_csv(city_dir / f"{split}.csv", index_col="datetime", parse_dates=True)
        df = engineer_features(df, info["lat"], info["lon"])
        df.to_csv(city_dir / f"{split}.csv")
        print(f"  {split}: {len(df)} rows, {len(df.columns)} columns")

print("\nDone! Ready for model training.")