import os
import glob
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

def extract_features(file_name):
    try:
        audio, sample_rate = librosa.load(file_name, res_type="kaiser_fast") 
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        max_pad = 200
        if mfccs.shape[1] > max_pad:
            mfccs = mfccs[:, :max_pad]
        else:
            pad_width = max_pad - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0,0), (0, pad_width)), mode="constant")
        return mfccs
    except Exception as e:
        return None

def main():
    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    print("Parsing audio dataset...")
    data_path = "Dataset/**/*.wav"
    files = glob.glob(data_path, recursive=True)
    
    features, labels = [], []
    for file in files:
        name = os.path.basename(file)
        parts = name.split("-")
        if len(parts) >= 3:
            emotion = int(parts[2]) - 1
            mfcc = extract_features(file)
            if mfcc is not None:
                features.append(mfcc)
                labels.append(emotion)
                
    X, y = np.array(features), np.array(labels)
    if len(X) == 0:
        print("No audio files found! Check dataset path.")
        return
        
    y_cat = to_categorical(y)
    # Reshape for Conv2D (samples, n_mfcc, time_steps, channels)
    X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)

    print("Building CNN model...")
    model = Sequential([
        Conv2D(64, (3, 3), padding='same', activation="relu", input_shape=(X_train.shape[1], X_train.shape[2], 1)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        Conv2D(128, (3, 3), padding='same', activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        Conv2D(256, (3, 3), padding='same', activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.3),
        
        Flatten(),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.4),
        Dense(y_cat.shape[1], activation="softmax")
    ])
    
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    
    # Callbacks for better convergence
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    lr_reduction = ReduceLROnPlateau(monitor='val_loss', patience=5, factor=0.5, min_lr=0.00001)

    print("Training model...")
    history = model.fit(
        X_train, y_train, 
        epochs=12, 
        batch_size=32, 
        validation_data=(X_test, y_test), 
        callbacks=[early_stop, lr_reduction],
        verbose=1
    )

    loss, acc = model.evaluate(X_test, y_test)
    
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
    y_true = np.argmax(y_test, axis=-1)
    cm = confusion_matrix(y_true, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Emotion Recognition - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        f.write(f"Emotion Recognition CNN Results:\nAccuracy: {acc:.4f}\nLoss: {loss:.4f}\n")
        
    model.save(os.path.join(out_dir, "emotion_model.h5"))
    print("All done!")

if __name__ == "__main__":
    main()
