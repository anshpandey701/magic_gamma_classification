"""Predict class from ten numeric feature values."""
import argparse,joblib,pandas as pd
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("features",nargs=10,type=float); a=p.parse_args()
    art=joblib.load("models/best_model.joblib"); X=pd.DataFrame([a.features],columns=art["features"]); model=art["model"]; y=int(model.predict(X)[0])
    print("g (gamma-ray signal)" if y else "h (hadronic background)")
    print("Gamma probability:",round(float(model.predict_proba(X)[0][1]),4))
if __name__=="__main__": main()
