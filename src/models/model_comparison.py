import numpy as np
import pandas as pd
import os
import mlflow

mlflow.set_tracking_uri("file:///C:/MLOps/mlruns")
mlflow.set_experiment("BGL_Log_Anomaly_Model_Comparison")

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

os.chdir(r"C:\MLOps\data")
train_data= pd.read_csv("train_data.csv")
y_df= pd.read_csv("y_df.csv")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest


#Isolation Forest- Label IF class as 1 n -1
Xi_train, Xi_test, yi_train, yi_test =  train_test_split(train_data, y_df['IF_Class'],
                                                    train_size=0.7,
                                                    test_size = 0.3,
                                                    random_state=100)
from sklearn.ensemble import IsolationForest
iso_model=IsolationForest(n_estimators=155, max_samples=5, contamination=float(.0665), \
                        max_features=9, bootstrap=False, n_jobs=-1, random_state=49, verbose=0)




#Label IF class as 0 n 1
X_train, X_test, y_train, y_test =  train_test_split(train_data, y_df['Class'],
                                                    train_size=0.7,
                                                    test_size = 0.3,
                                                    random_state=100)
#Random Forest
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

#XGBoost
from xgboost import XGBClassifier
xgb_model = XGBClassifier(silent=False, 
                      scale_pos_weight=1,
                      learning_rate=0.2,  
                      colsample_bytree = 0.7,
                      subsample = 0.7,
                      objective='binary:logistic', 
                      n_estimators=100, 
                      min_child_weight=1,
                      reg_alpha = 0.01,
                      max_depth=9, 
                      gamma=.3)

from src.training.train_with_mlflow import train_and_log_model

results = []

results.append(train_and_log_model(
    rf_model,
    "RandomForest",
    X_train,
    X_test,
    y_train,
    y_test
))

results.append(train_and_log_model(
    xgb_model,
    "XGBoost",
    X_train,
    X_test,
    y_train,
    y_test
))

results.append(train_and_log_model(
    iso_model,
    "IsolationForest",
    Xi_train,
    Xi_test,
    yi_train,
    yi_test
))