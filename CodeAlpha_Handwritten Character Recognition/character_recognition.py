import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

def main():
    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading dataset...")
    train_data = pd.read_csv("Dataset/fashion-mnist_train.csv")
    test_data = pd.read_csv("Dataset/fashion-mnist_test.csv")

    y_train = train_data["label"].values
    X_train = train_data.drop("label", axis=1).values
    y_test_raw = test_data["label"].values
    X_test = test_data.drop("label", axis=1).values

    X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test_raw, 10)

    print("Setting up CNN...")
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.2),
        Conv2D(64, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(10, activation="softmax")
    ])

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

    print("Training model...")
    history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.1, verbose=1)

    print("Testing model...")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {acc:.4f}")

    # Visualizations
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_history.png"))
    plt.close()
    
    preds = np.argmax(model.predict(X_test), axis=-1)
    cm = confusion_matrix(y_test_raw, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges')
    plt.title('Fashion MNIST - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    with open(os.path.join(out_dir, "evaluation.txt"), "w") as f:
        f.write(f"Fashion MNIST CNN\nTest Accuracy: {acc:.4f}\nLoss: {loss:.4f}\n")
        
    model.save(os.path.join(out_dir, "fashion_mnist_cnn.h5"))
    print("Saved model and outputs.")

if __name__ == "__main__":
    main()
