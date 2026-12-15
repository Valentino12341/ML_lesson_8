# PCA = Principal Component Analysis
# PCA reduces the number of features in a dataset

# Scaling = changing all values to a range between 0 and 1

import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("titanic223.csv")

# Select numerical features and remove missing values :)
data = data[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]]
data = data.dropna()

# S
target = data["Survived"]
data = data.drop(columns=["Survived"])

print(data.head())
print(data.info())

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaler.fit(data)

scaledData = scaler.transform(data)

from sklearn.decomposition import PCA

pca = PCA(n_components=4)

pca.fit(scaledData)

newData = pca.transform(scaledData)

print("The actual data:", scaledData.shape)
print("Transformed data:", newData.shape)

# Visualize i t
# the colors show wo survived and who not 

plt.figure(figsize=(10,10))
plt.scatter(newData[:,0], newData[:,1], c=target)

plt.xlabel("First principal component")
plt.ylabel("Second principal component")
plt.show()