import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load data
X = np.load('X_features.npy')
y_raw = np.load('y_labels.npy', allow_pickle=True)
print(f"X={X.shape}, emotions={np.unique(y_raw)}")

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y_raw)
n_classes = len(le.classes_)
print(f"Classes: {le.classes_}")
joblib.dump(le, 'label_encoder.pkl')

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, 'scaler.pkl')

# Split data
X_tmp, X_test, y_tmp, y_test = train_test_split(X_scaled, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.15, random_state=42, stratify=y_tmp)
print(f"Train={len(X_train)} Val={len(X_val)} Test={len(X_test)}")

y_train_cat = to_categorical(y_train, n_classes)
y_val_cat   = to_categorical(y_val, n_classes)
y_test_cat  = to_categorical(y_test, n_classes)

# Build model
model = Sequential([
    Dense(512, activation='relu', input_shape=(X_train.shape[1],)),
    BatchNormalization(), Dropout(0.3),
    Dense(256, activation='relu'),
    BatchNormalization(), Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(n_classes, activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True, verbose=1),
    ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=0)
]
history = model.fit(X_train, y_train_cat, validation_data=(X_val, y_val_cat),
    epochs=100, batch_size=32, callbacks=callbacks, verbose=1)

# Evaluate
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\n=== TEST ACCURACY: {acc*100:.2f}% ===")
y_pred = np.argmax(model.predict(X_test), axis=1)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(history.history['accuracy'], label='Train')
axes[0].plot(history.history['val_accuracy'], label='Val')
axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].grid(True)
axes[1].plot(history.history['loss'], label='Train')
axes[1].plot(history.history['val_loss'], label='Val')
axes[1].set_title('Loss'); axes[1].legend(); axes[1].grid(True)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[2])
axes[2].set_title('Confusion Matrix')
axes[2].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('training_results.png', dpi=150, bbox_inches='tight')

model.save('emotion_model.h5')
print("All saved!")