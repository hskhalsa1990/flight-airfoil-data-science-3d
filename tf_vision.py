"""python tf_vision.py   CNN on 8x8 digits with TensorFlow; uses a CUDA GPU if it finds one."""
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

print("GPUs:", tf.config.list_physical_devices("GPU") or "none, using CPU")
tf.keras.utils.set_random_seed(0)
d = load_digits()
x = d.images[..., None] / 16
x_tr, x_te, y_tr, y_te = train_test_split(x, d.target, test_size=0.25, stratify=d.target,
                                          random_state=0)
model = tf.keras.Sequential([
    tf.keras.layers.Input((8, 8, 1)),
    tf.keras.layers.Conv2D(16, 3, activation="relu"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_tr, y_tr, epochs=20, batch_size=32, verbose=0)
print(f"Test accuracy: {model.evaluate(x_te, y_te, verbose=0)[1]:.3f}")
