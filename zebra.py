import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew, chi2_contingency
from sklearn.preprocessing import LabelEncoder, PowerTransformer

data = pd.read_csv('ZZ.csv')

print("Skewness of Income:", skew(data['Income']))

pt = PowerTransformer(method='yeo-johnson')
data['Income_transformed'] = pt.fit_transform(data[['Income']])
print("\nTransformed Income:\n", data['Income_transformed'])

le = LabelEncoder()
data['Gender_encoded'] = le.fit_transform(data['Gender'])
data['Purchased_encoded'] = le.fit_transform(data['Purchased'])

contingency_table = pd.crosstab(data['Gender_encoded'], data['Purchased_encoded'])
chi2, p, dof, expected = chi2_contingency(contingency_table)
print("\nChi-Square Test between Gender and Purchased:")
print(f"Chi2 = {chi2:.2f}, p-value = {p:.4f}")

print("\nCorrelation Matrix:")
print(data[['Age', 'Income_transformed']].corr())

sns.histplot(data['Income'], kde=True)
plt.title("Original Income Distribution")
plt.show()

sns.histplot(data['Income_transformed'], kde=True)
plt.title("Transformed Income Distribution")
plt.show()