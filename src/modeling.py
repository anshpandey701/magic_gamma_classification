"""Leakage-safe model pipelines."""
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
def build_models(seed=42):
    def scaled(estimator): return Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",estimator)])
    return {"Dummy":DummyClassifier(strategy="most_frequent"),"KNN":scaled(KNeighborsClassifier(n_neighbors=7)),"Gaussian Naive Bayes":scaled(GaussianNB()),"Logistic Regression":scaled(LogisticRegression(max_iter=2000,class_weight="balanced",random_state=seed)),"RBF SVM":scaled(SVC(kernel="rbf",probability=True,class_weight="balanced",random_state=seed)),"Random Forest":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=seed,n_jobs=-1))]),"ANN (MLP)":scaled(MLPClassifier(hidden_layer_sizes=(64,32),max_iter=400,early_stopping=True,random_state=seed))}
