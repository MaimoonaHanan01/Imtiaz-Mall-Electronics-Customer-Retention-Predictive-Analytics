import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

print("🔄 Step 1: Generating Synthetic Dataset matching project specs...")

# Seed for reproducibility
np.random.seed(42)
n_samples = 1000

# Generate base features
customer_ids = [f"CUST_{1000 + i}" for i in range(n_samples)]
ages = np.random.randint(18, 80, size=n_samples)
genders = np.random.choice(["Male", "Female", "Other"], size=n_samples, p=[0.48, 0.48, 0.04])
income_levels = np.random.choice(["Low", "Medium", "High"], size=n_samples, p=[0.3, 0.5, 0.2])
addresses = [f"Area_{np.random.randint(1, 50)}, Karachi" for _ in range(n_samples)]
tx_ids = [f"TX_{5000 + i}" for i in range(n_samples)]

start_date = datetime(2020, 1, 1)
purchase_dates = [start_date + timedelta(days=int(np.random.randint(0, 1400))) for _ in range(n_samples)]

prod_ids = [f"PROD_{np.random.randint(100, 200)}" for _ in range(n_samples)]
categories = np.random.choice(["Smartphones", "TVs", "Audio", "Laptops"], size=n_samples)
brands = np.random.choice(["Samsung", "Sony", "Apple", "Dell"], size=n_samples)
purchase_amounts = np.random.randint(10, 500, size=n_samples)
avg_spending = purchase_amounts * np.random.uniform(0.8, 1.2, size=n_samples)
freq_per_month = np.random.randint(1, 12, size=n_samples)
brand_affinity = np.random.randint(0, 11, size=n_samples)
pref_categories = categories.copy()

# Temporal components
months = [d.strftime("%B") for d in purchase_dates]
years = [str(d.year) for d in purchase_dates]
seasons = np.random.choice(["Summer", "Winter", "Spring", "Autumn"], size=n_samples)
will_purchase = np.random.choice([0, 1], size=n_samples, p=[0.15, 0.85])

# Assemble into DataFrame
df = pd.DataFrame({
    "Customer_ID": customer_ids, "Age": ages, "Gender": genders, "Income_Level": income_levels,
    "Address": addresses, "Transaction_ID": tx_ids, "Purchase_Date": purchase_dates,
    "Product_ID": prod_ids, "Product_Category": categories, "Brand": brands,
    "Purchase_Amount": purchase_amounts, "Average_Spending_Per_Purchase": avg_spending.astype(int),
    "Purchase_Frequency_Per_Month": freq_per_month, "Brand_Affinity_Score": brand_affinity,
    "Product_Category_Preferences": pref_categories, "Month": months, "Year": years,
    "Season": seasons, "Will_Purchase_Next_Month": will_purchase
})

# Inject exact missing values as empty strings initially to mimic your raw dataset
missing_rules = {
    "Customer_ID": 0.044, "Gender": 0.048, "Income_Level": 0.05, "Address": 0.047,
    "Transaction_ID": 0.05, "Purchase_Date": 0.048, "Product_ID": 0.049,
    "Product_Category": 0.06, "Brand": 0.058, "Product_Category_Preferences": 0.043,
    "Month": 0.053, "Year": 0.052, "Season": 0.048
}

for col, pct in missing_rules.items():
    mask = np.random.rand(n_samples) < pct
    df.loc[mask, col] = ""

# Save raw dataset
df.to_csv("imtiaz_electronics_raw.csv", index=False)
print("💾 Saved raw dataset to 'imtiaz_electronics_raw.csv'")

print("\n⚙️ Step 2: Preprocessing and Cleaning Data...")
# Convert empty spaces to NaN
df.replace("", np.nan, inplace=True)

# Impute missing categorical values with Mode
for col in ["Gender", "Income_Level", "Product_Category", "Brand", "Season", "Month", "Year"]:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Impute missing identifiers/strings with generic fallbacks
df["Customer_ID"].fillna("UNKNOWN_CUST", inplace=True)
df["Transaction_ID"].fillna("UNKNOWN_TX", inplace=True)
df["Product_ID"].fillna("UNKNOWN_PROD", inplace=True)
df["Address"].fillna("Unknown Address", inplace=True)
df["Product_Category_Preferences"].fillna(df["Product_Category"], inplace=True)
df["Purchase_Date"].fillna(method='ffill', inplace=True)

print("✅ Data cleaning complete. No missing values remain.")

print("\n📊 Step 3: Running Machine Learning Models...")

# Encode Categorical features for Machine Learning
le = LabelEncoder()
df_encoded = df.copy()
for col in ["Gender", "Income_Level", "Product_Category", "Brand", "Season"]:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# --- MODULE 3: REGRESSION & DECISION TREE ---
# 1. Linear Regression: Predict Purchase_Amount based on Age and Brand Affinity
X_reg = df_encoded[["Age", "Brand_Affinity_Score"]]
y_reg = df_encoded["Purchase_Amount"]
reg_model = LinearRegression().fit(X_reg, y_reg)
print(f"📈 Linear Regression Score ($R^2$): {reg_model.score(X_reg, y_reg):.4f}")

# 2. Decision Tree Classification: Predict if customer will buy next month
X_clf = df_encoded[["Age", "Gender", "Income_Level", "Purchase_Amount", "Brand_Affinity_Score"]]
y_clf = df_encoded["Will_Purchase_Next_Month"]
X_train, X_test, y_train, y_test = train_test_split(X_clf, y_clf, test_test_split=0.2, random_state=42)

clf_model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print(f"🌳 Decision Tree Accuracy Score: {clf_model.score(X_test, y_test):.4f}")

# --- MODULE 4: CLUSTERING ANALYSIS ---
# K-Means Clustering on Customer Value Features
X_cluster = df_encoded[["Purchase_Amount", "Average_Spending_Per_Purchase", "Purchase_Frequency_Per_Month"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_scaled)
df["Cluster_Labels"] = kmeans.labels_
print("🤖 K-Means Clustering execution completed successfully.")

# Save final processed output
df.to_csv("imtiaz_electronics_analyzed.csv", index=False)
print("\n🎉 Success! Processed and segmented dataset saved as 'imtiaz_electronics_analyzed.csv'")
