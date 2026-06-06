import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

def main():
    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    
    print("Loading datasets...")
    train_df = pd.read_csv("dataset/cs-training.csv")
    train_df.fillna(train_df.median(), inplace=True)

    y = train_df["SeriousDlqin2yrs"]
    X = train_df.drop(["SeriousDlqin2yrs", "Unnamed: 0"], axis=1, errors="ignore")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Random Forest model...")
    rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    preds = rf.predict(X_val)
    report = classification_report(y_val, preds)
    print(report)
    
    # Visualizations
    cm = confusion_matrix(y_val, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm')
    plt.title('Credit Scoring - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()
    
    feat_importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    feat_importances.head(10).plot(kind='barh', color='skyblue')
    plt.title('Credit Scoring - Top 10 Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_importance.png"))
    plt.close()

    with open(os.path.join(out_dir, "validation_report.txt"), "w") as f:
        f.write("Credit Scoring Model Results:\n\n")
        f.write(report)
        
    joblib.dump(rf, os.path.join(out_dir, "rf_credit_model.pkl"))
    print("Done! Plots and model saved in the output folder.")

if __name__ == "__main__":
    main()
