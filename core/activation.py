import numpy as np

class Activation:
    
    @staticmethod
    def sigmoid(x):
        return 1 / ( 1 + np.exp(-x) )

    @staticmethod
    def sigmoid_derivative(x):
        sig = Activation.sigmoid(x)
        return sig * (1 - sig)

    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        return np.where(x > 0, 1, 0)

    @staticmethod
    def tanh(x):
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        return 1 - np.tanh(x) ** 2
    
    @staticmethod
    def get(name):
        activations = {
            'sigmoid': Activation.sigmoid,
            'relu': Activation.relu,
            'tanh': Activation.tanh
        }

        return activations[name]
    
    @staticmethod
    def derivative(name, X):
        activations = {
            'sigmoid': Activation.sigmoid_derivative,
            'relu': Activation.relu_derivative,
            'tanh': Activation.tanh_derivative
        }

        return activations[name](X)