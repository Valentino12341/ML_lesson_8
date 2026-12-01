#PCA  = principle Component Analysis

#scaling = for example you have 100 digets and u need to define them as 0 or 1 so under 50 becomes 0 and above becomes 1 for example 



import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

data= load_breast_cancer()
target = data["target"]
data = pd.DataFrame(data["data"],columns = data["feature_names"])

print(data.head())

print(data.info())

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaler.fit(data)

scaledData = scaler.transform(data)

from sklearn.decomposition import PCA

pca = PCA(n_components=2)

pca.fit(scaledData)

newData = pca.transform(scaledData)

print("the actual data:",scaledData.shape)
print("Transformed data:",newData.shape)

plt.figure(figsize=(10,10))
plt.scatter(newData[:,0],newData[:,1],c=target)

plt.xlabel("first principle component")
plt.ylabel("second principle component")
plt.show()
