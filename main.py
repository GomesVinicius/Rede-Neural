import numpy as np
from core.loss import Loss
import matplotlib.pyplot as plt
from models.nn import NeuralNetwork

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# plt.figure(figsize=(8, 6))
# plt.scatter(X[y[:, 0] == 0][:, 0], X[y[:, 0] == 0][:, 1], c='red', label='Class 0')
# plt.scatter(X[y[:, 0] == 1][:, 0], X[y[:, 0] == 1][:, 1], c='blue', label='Class 0')
# plt.xlabel('X1')
# plt.ylabel('X2')
# plt.title('XOR Dataset Visualization')
# plt.grid(True)
# plt.legend()
# plt.show()

nn = NeuralNetwork()
nn.add_layer(input_size=X.shape[1], output_size=32, activation='relu')
nn.add_layer(input_size=32, output_size=16, activation='relu')
nn.add_layer(input_size=16, output_size=8, activation='relu')
nn.add_layer(input_size=8, output_size=1, activation='sigmoid')

epochs = 1000
learning_rate = 0.1
loss_function = Loss.get('mse')

nn.train(X, y, epochs=epochs, learning_rate=learning_rate, loss_function=loss_function)

prediction = nn.predict([[0,0]])
print(f'Prediction: {prediction[0,0]>0.5}')
prediction = nn.predict([[0,1]])
print(f'Prediction: {prediction[0,0]>0.5}')
prediction = nn.predict([[1,0]])
print(f'Prediction: {prediction[0,0]>0.5}')
prediction = nn.predict([[1,1]])
print(f'Prediction: {prediction[0,0]>0.5}')
