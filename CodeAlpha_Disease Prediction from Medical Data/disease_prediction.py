import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def main():
    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading heart disease dataset...")
    df = pd.read_csv("Dataset/heart_disease_uci.csv")
    
    if "id" in df.columns:
        df = df.drop("id", axis=1)
        
    target_col = "num" if "num" in df.columns else "target"
    df = df.dropna()
    
    if target_col not in df.columns:
        target_col = df.columns[-1]

    df[target_col] = df[target_col].apply(lambda x: 1 if x > 0 else 0)

    X = df.drop(target_col, axis=1)
    X = pd.get_dummies(X, drop_first=True)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    print(f"Accuracy: {acc:.4f}")
    print(report)

    # Visualizations
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
    plt.title('Disease Prediction - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()
    
    feat_importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    feat_importances.head(10).plot(kind='barh', color='mediumseagreen')
    plt.title('Disease Prediction - Top 10 Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_importance.png"))
    plt.close()

    with open(os.path.join(out_dir, "disease_report.txt"), "w") as f:
        f.write(f"Heart Disease Prediction RF\nAccuracy: {acc:.4f}\n\n")
        f.write(report)
        
    joblib.dump(rf, os.path.join(out_dir, "disease_rf_model.pkl"))
    print("Done!")

if __name__ == "__main__":
    main()
