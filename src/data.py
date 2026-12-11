"""Download and load the UCI MAGIC Gamma Telescope dataset."""
from pathlib import Path
import pandas as pd
import requests
URL = "https://archive.ics.uci.edu/static/public/159/magic04.data"
FEATURES = ["fLength","fWidth","fSize","fConc","fConc1","fAsym","fM3Long","fM3Trans","fAlpha","fDist"]
COLUMNS = FEATURES + ["class"]
def load_data(path="data/magic04.data"):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        response=requests.get(URL,timeout=60); response.raise_for_status(); path.write_bytes(response.content)
    df=pd.read_csv(path,header=None,names=COLUMNS)
    if df.empty or df.shape[1]!=11: raise ValueError("Expected 10 features and one target column.")
    if not set(df["class"].unique()).issubset({"g","h"}): raise ValueError("Expected g/h class labels.")
    df[FEATURES]=df[FEATURES].apply(pd.to_numeric,errors="raise")
    df["target"]=(df["class"]=="g").astype(int)
    return df
