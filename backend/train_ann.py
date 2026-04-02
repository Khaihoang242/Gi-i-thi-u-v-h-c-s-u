import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Dữ liệu giả
X = np.array([
    [20, 1000],
    [25, 2000],
    [30, 3000],
    [40, 4000],
    [50, 5000]
])

y = np.array([0,0,1,1,1])

model = Sequential([
    Dense(8, activation='relu', input_shape=(2,)),
    Dense(4, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy')

model.fit(X, y, epochs=50)

model.save("ann_model.h5")
