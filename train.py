import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

def load_data():
    print("Loading MNIST data...")
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    x_train, x_test = x_train / 255.0, x_test / 255.0
    
    x_train = x_train.reshape((x_train.shape[0], 28, 28, 1))
    x_test = x_test.reshape((x_test.shape[0], 28, 28, 1))
    
    return (x_train, y_train), (x_test, y_test)

def build_model():
    print("Building CNN model...")
    model = models.Sequential()
    
    # Convolutional Base
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    
    # Dense Layers
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    # GPU check
    print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
    
    (x_train, y_train), (x_test, y_test) = load_data()
    model = build_model()
    
    print("Starting training...")
    history = model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)
    
    print("Saving model...")
    model.save('mnist_cnn_model.keras')
    print("Model saved to mnist_cnn_model.keras")

if __name__ == "__main__":
    main()
