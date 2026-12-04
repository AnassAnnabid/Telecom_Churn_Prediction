import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
df = pd.read_csv('Telco-Customer-Churn.csv')


print(df.info())
print(df.describe())
print(df.isnull().sum())
df.drop('customerID', axis=1, inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')


df.dropna(inplace=True)


le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'K-Nearest Neighbors': KNeighborsClassifier()
}

results = []

# Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append((name, acc))

    print(f"\n📊 {name} Results:")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
results_df = pd.DataFrame(results, columns=["Model", "Accuracy"]).sort_values(by="Accuracy", ascending=False)

rf = RandomForestClassifier()
rf.fit(X_train, y_train)

# Create one figure containing all plots
fig, axes = plt.subplots(4, 2, figsize=(18, 22))

sns.barplot(data=results_df, x="Accuracy", y="Model", palette="mako", ax=axes[0, 0])
axes[0, 0].set_title("Model Accuracy Comparison")
axes[0, 0].set_xlim(0.6, 1.0)

sns.countplot(data=df, x='Churn', palette='Set2', ax=axes[0, 1])
axes[0, 1].set_title('Distribution of Churned vs Not Churned Customers')
axes[0, 1].set_xlabel('Churn (0 = No, 1 = Yes)')
axes[0, 1].set_ylabel('Count')

corr = df.corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', fmt=".2f", linewidths=0.5, ax=axes[1, 0])
axes[1, 0].set_title('Correlation Heatmap')

importances = pd.Series(rf.feature_importances_, index=X.columns)
top_importances = importances.nlargest(10).sort_values()
top_importances.plot(kind='barh', ax=axes[1, 1], color='teal')
axes[1, 1].set_title('Top 10 Important Features for Churn Prediction')
axes[1, 1].set_xlabel('Importance')

churn_counts = df['Churn'].value_counts()
labels = churn_counts.index
sizes = churn_counts.values
colors = ['#66b3ff','#ff9999']

axes[2, 0].pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, explode=(0, 0.1))
axes[2, 0].set_title('Customer Churn Distribution')
axes[2, 0].axis('equal')

sns.histplot(data=df, x='tenure', hue='Churn', bins=30, kde=True, ax=axes[2, 1])
axes[2, 1].set_title('Tenure Distribution by Churn')
axes[2, 1].set_xlabel('Tenure (months)')
axes[2, 1].set_ylabel('Number of Customers')

sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, ax=axes[3, 0])
axes[3, 0].set_title("Monthly Charges Distribution by Churn")
axes[3, 0].set_xlabel("Monthly Charges")
axes[3, 0].set_ylabel("Density")

axes[3, 1].axis('off')
plt.tight_layout()
plt.show()