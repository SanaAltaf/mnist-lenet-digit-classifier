# ===============================
# EE267 HW4 • Problem 1 (TF/Keras)
# LeNet on MNIST
# ===============================
# 0) Imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers import numpy as np
import matplotlib.pyplot as plt
# 1) Load MNIST digits
# Keras gives us (train_images, train_labels), (test_images, test_labels)
# Images are 28x28 grayscale; labels are integers 0..9 (matches your slides)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
                    # 2) Preprocess
# - Convert from uint8 [0,255] -> float32 [0,1] for stable training
# - Add a channel dimension so each image is (28,28,1) instead of (28,28)
x_train
x_test
x_train
    = x_train.astype("float32") / 255.0
= x_test.astype("float32") / 255.0
= np.expand_dims(x_train, axis=-1) # shape: (60000, 28, 28, 1)
          
 x_test = np.expand_dims(x_test, axis=-1) # shape: (10000, 28, 28, 1)
     #
#
#
#
#
LeNet).
model = keras.Sequential([
3) Build a LeNet-style model LeNet-5 (from lecture) uses:
  Conv(5x5, 6 filters) -> AvgPool -> Conv(5x5, 16) -> AvgPool -> FC(120) -> FC(84) -> FC(10 softmax)
  We'll use ReLU (common today) and AveragePooling2D (faithful to
   layers.Input(shape=(28, 28, 1)), images
layers.Conv2D(6, (5,5), activation="relu"), of size 5x5
layers.AveragePooling2D(pool_size=(2,2)),
# input layer for 28x28x1
# conv block 1: 6 filters
# downsample by factor of
# conv block 2: 16 filters
# downsample again
# flatten 2D feature maps
# fully connected layer 1
# fully connected layer 2
# output: 10 class
           2
layers.Conv2D(16, (5,5), activation="relu"), of size 5x5
layers.AveragePooling2D(pool_size=(2,2)),
layers.Flatten(), -> 1D vector
layers.Dense(120, activation="relu"), layers.Dense(84, activation="relu"), layers.Dense(10, activation="softmax")
probabilities
])
# Optional: see the parameter counts and shapes
model.summary()
                      # 4) Compile (choose optimizer, loss, metrics)
# - Loss: sparse_categorical_crossentropy (because labels are integers 0..9)
# - Optimizer: SGD with momentum (classic for LeNet; Adam also works) model.compile(
optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9), loss="sparse_categorical_crossentropy",
metrics=["accuracy"]
           
)
# 5) Train
# - validation_split=0.1 will hold out 10% of training as validation history = model.fit(
x_train, y_train, epochs=12, batch_size=128, validation_split=0.1, shuffle=True
)
# 6) Evaluate on the test set (data the model never saw during training)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0) print(f"Test accuracy: {test_acc:.4f}")
# 7) Plot learning curves (good for your report)
plt.figure()
plt.plot(history.history["accuracy"], label="train acc") plt.plot(history.history["val_accuracy"], label="val acc") plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("LeNet on MNIST — Accuracy")
plt.legend(); plt.show()
plt.figure()
plt.plot(history.history["loss"], label="train loss") plt.plot(history.history["val_loss"], label="val loss") plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("LeNet on MNIST — Loss")
plt.legend(); plt.show()
# 8) (Optional) Look at a few predictions
pred = np.argmax(model.predict(x_test[:16]), axis=1) print("Predictions for first 16 test images:", pred) print("True labels:   ", y_test[:16])