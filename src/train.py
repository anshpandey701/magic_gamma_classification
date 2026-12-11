"""Train and compare classifiers."""
from pathlib import Path
import json, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,classification_report,ConfusionMatrixDisplay,RocCurveDisplay
from src.data import load_data,FEATURES
from src.modeling import build_models

def main():
    df=load_data(); X,y=df[FEATURES],df["target"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42); rows=[]; fitted={}
    for name,model in build_models().items():
        scores=cross_val_score(model,Xtr,ytr,cv=cv,scoring="f1")
        model.fit(Xtr,ytr); fitted[name]=model; rows.append({"model":name,"cv_f1_mean":scores.mean(),"cv_f1_std":scores.std()})
        print(f"{name}: CV F1={scores.mean():.4f}")
    best_name=max(rows,key=lambda x:x["cv_f1_mean"])["model"]; best=fitted[best_name]
    pred=best.predict(Xte); proba=best.predict_proba(Xte)[:,1]
    metrics={"model":best_name,"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred,zero_division=0),"f1":f1_score(yte,pred,zero_division=0),"roc_auc":roc_auc_score(yte,proba)}
    Path("models").mkdir(exist_ok=True); Path("reports/figures").mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":best,"features":FEATURES},"models/best_model.joblib")
    comp=pd.DataFrame(rows).sort_values("cv_f1_mean",ascending=False); comp.to_csv("reports/model_comparison.csv",index=False)
    Path("reports/metrics.json").write_text(json.dumps(metrics,indent=2))
    Path("reports/classification_report.txt").write_text(classification_report(yte,pred,target_names=["Hadron (h)","Gamma (g)"]))
    ax=comp.sort_values("cv_f1_mean").plot.barh(x="model",y="cv_f1_mean",legend=False,xerr="cv_f1_std"); ax.set(xlabel="5-fold CV F1",title="Model comparison"); plt.tight_layout(); plt.savefig("reports/figures/model_comparison.png",dpi=160); plt.close()
    ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=["Hadron (h)","Gamma (g)"]); plt.tight_layout(); plt.savefig("reports/figures/confusion_matrix.png",dpi=160); plt.close()
    RocCurveDisplay.from_predictions(yte,proba); plt.tight_layout(); plt.savefig("reports/figures/roc_curve.png",dpi=160); plt.close()
    print("Selected:",best_name); print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
