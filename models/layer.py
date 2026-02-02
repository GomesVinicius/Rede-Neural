import numpy as np
from core.activation import Activation

class Layer:
    def __init__(self, input_size, output_size, activation='relu'):
        self.p_peso = None

        self.input_size = input_size
        self.output_size = output_size
        self.activation_name = activation
        self.activation = Activation.get(activation)

        limit = np.sqrt(6 / (input_size + output_size))
        self.weights = np.random.uniform(-limit, limit, (input_size, output_size))

        self.bias = np.zeros((1, output_size))

        self.input_data = None
        self.z = None #valor quando multiplica o valor dos outpus e faz a soma
        self.a = None #quando passa por uma função de ativação

    def forward(self, inputs):
        self.input_data = inputs
        self.z = np.dot(inputs, self.weights) + self.bias
        # print(self.z)
        self.a = self.activation(self.z)

        return self.a
    
    def backward(self, dA, learning_rate):
        activation_derivative = Activation.derivative(self.activation_name, self.z)

        dZ = dA * activation_derivative

        dW = np.dot(self.input_data.T, dZ) /  self.input_data.shape[0]

        dB = np.mean(dZ, axis=0, keepdims=True)

        self.weights -= learning_rate * dW
        self.bias -= learning_rate * dB

        self.p_peso = {'peso': self.weights, 'bias': self.bias}
        print(self.p_peso)

        return np.dot(dZ, self.weights.T)