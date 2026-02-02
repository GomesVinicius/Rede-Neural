import numpy as np

class Loss:
    @staticmethod
    def mse(y_true, y_pred):
        loss = np.mean((y_true - y_pred) **2)
        gradient = -2 * (y_true - y_pred) / y_true.shape[0]

        return loss, gradient

    @staticmethod
    def cross_entropy(y_true, y_pred):
        epsilon = 1e-12
        y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
        loss = -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]

        gradient = 2 * (y_pred /  y_true) / y_true.shape[0]

        return loss, gradient
    
    def get(name):
        losses = {
            'mse': Loss.mse,
            'cross_entropy': Loss.cross_entropy
        }

        return losses[name]
