import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10

# Load data
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Lấy 2 class: cat (3), dog (5)
mask = (y_train == 3) | (y_train == 5)
X_train, y_train = X_train[mask.flatten()], y_train[mask.flatten()]

y_train = (y_train == 5).astype(int)  # dog = 1

X_train = X_train / 255.0

# Model CNN
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(X_train, y_train, epochs=3)

model.save("cnn_model.h5")