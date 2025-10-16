#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 14:35:25 2025
@author: mustafaemirata
"""



import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import missingno as msno  # kayıp veri analizi
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import precision_score, confusion_matrix
from sklearn import tree



df = pd.read_csv("water_potability.csv")
describe = df.describe()
df.info()

#  Bağımlı değişken analizi (Potability)

d = df["Potability"].value_counts().reset_index()
d.columns = ["Potability", "count"]

d["Potability"] = d["Potability"].map({0: "Not Potable", 1: "Potable"})

fig = px.pie(
    d,
    values="count",
    names="Potability",
    hole=0.35,
    opacity=0.8,
    labels={"Potability": "Water Type", "count": "Number of Samples"},
    title="Pie Chart of Potability Feature"
)

# Grafik düzeni
fig.update_traces(textposition="outside", textinfo="percent+label")

# Grafiği göster ve kaydet
fig.show()
fig.write_html("icilebilir_su_analiz.html")

#korelasyın
plt.figure(figsize=(10, 8))
sns.clustermap(
    df.corr(numeric_only=True),
    cmap="vlag",                    
    dendrogram_ratio=(0.1, 0.2),      
    annot=True,
    linewidths=0.8,
    figsize=(10, 8)
)
plt.show()

#featureslerin birbirine göre dağılımı
non_potable=df.query("Potability==0")
potable=df.query("Potability==1")

plt.figure()
for ax,col in enumerate(df.columns[:9]):
    plt.subplot(3,3,ax+1)
    plt.title(col)
    sns.kdeplot(x=non_potable[col],label="Non Potable")
    sns.kdeplot(x=potable[col],label="Potable")
    
    plt.legend()
plt.tight_layout()

#missing value
msno.matrix(df)
plt.show()

# preprocessing -> kayıp verileri ayıkla, train/test split, normalizasyon
print(df.isnull().sum())
df["ph"].fillna(value=df["ph"].mean(),inplace=True)
df["Sulfate"].fillna(value=df["Sulfate"].mean(),inplace=True)
df["Trihalomethanes"].fillna(value=df["Trihalomethanes"].mean(),inplace=True)
print(df.isnull().sum().sum())

#train test split
X=df.drop("Potability",axis=1)
y=df["Potability"].values
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42 )

#min-max normalizasyonu -> 0-1 arasına sıkıştır

X_train_max=np.max(X_train)
X_train_min=np.min(X_train)

X_train=(X_train-X_train_min)/(X_train_max-X_train_min)  # 0-1 arasına sıkışmış farklı değerler.
X_test=(X_test-X_train_min)/(X_train_max-X_train_min)  # 0-1 arasına sıkışmış farklı değerler. X_traine göre işlem yapılır.

# modelleme -> decision tree, random forest
models=[
        ("DTC",DecisionTreeClassifier(max_depth=3)),
        ("RFC",RandomForestClassifier())]
finalResult=[] #score
cmList=[] #confusion matrix

for name,model in models:
    model.fit(X_train,y_train)
    model_result=model.predict(X_test)
    
    score=precision_score(y_test,model_result)
    finalResult.append((name,score))

    cm=confusion_matrix(y_test, model_result)
    cmList.append((name,cm))
print(finalResult)

for name,i in cmList:
    plt.figure()
    sns.heatmap(i,annot=True,linewidths=0.8,fmt=".1f")
    plt.title(name)
    plt.show()

# evaluation -> görselleştirme
dt_clf=models[0][1]
plt.figure(figsize=(15,10))
tree.plot_tree(dt_clf,feature_names=df.columns.tolist()[:-1],class_names=["0","1"],filled=True,precision=5 )#sonuncu olan potability'i çıkarmak için
plt.show()  

#en tepedeki en önemli değerdir



# hyperparameter tuning -> random forest
model_params={
    "Random Forest":{
            "model":RandomForestClassifier(),
            "params":{
                    "n_estimators":[10,50,100],
                    "max_features":["auto","sqrt","log2"],
                    "max_depth":list(range(1,21,3)) 
                
                }
        
        
        }   
    }
cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=2)
scores=[]
for model_name,params in model_params.items():
    rs=RandomizedSearchCV(params["model"],params["params"],cv=cv,n_iter=10)
    rs.fit(X,y)
    scores.append([model_name,dict(rs.best_params_),rs.best_score_])
print(scores)

    








