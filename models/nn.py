import numpy as np
from models.layer import Layer

class NeuralNetwork:
    def __init__(self):
        self.layers = []

    def add_layer(self, input_size, output_size, activation='relu'):
        self.layers.append(Layer(input_size=input_size, output_size=output_size, activation=activation))

    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer.forward(inputs)

        return inputs

    def backward(self, loss_gradient, learning_rate):
        for layer in reversed(self.layers):
            loss_gradient = layer.backward(loss_gradient, learning_rate)

    def train(self, X, y, epochs, learning_rate, loss_function):
        for epoch in range(epochs):
            output = self.forward(X)
            # print(output)
            loss, loss_gradient = loss_function(y, output)

            self.backward(loss_gradient=loss_gradient, learning_rate=learning_rate)
            print(f'Epoch {epoch}, Loss: {loss:.6f}')

    def predict(self, X):
        # print(f'{self.}')
        return self.forward(X)
