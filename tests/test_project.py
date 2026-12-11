import pandas as pd
from src.data import FEATURES
from src.modeling import build_models
def test_feature_count(): assert len(FEATURES)==10
def test_models_fit_predict():
    X=pd.DataFrame([[float(i+j) for j in range(10)] for i in range(40)],columns=FEATURES); y=pd.Series([0,1]*20)
    for model in build_models().values():
        model.fit(X,y); pred=model.predict(X.iloc[:3]); assert len(pred)==3; assert set(pred).issubset({0,1})
