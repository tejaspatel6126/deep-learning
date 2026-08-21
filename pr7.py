import numpy as np
import matplotlib.pyplot as plt

#generate synthetic data
x=np.linspace(-10,10,200)

#activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0,x)

#compute outputs

y_sigmoid = sigmoid(x)
y_tanh = tanh(x)
y_relu = relu(x)

#plot graph 

plt.figure(figsize=(10,6))
plt.plot(x,y_sigmoid,label='sigmoid')
plt.plot(x,y_tanh,label='Tanh')
plt.plot(x,y_relu,label='ReLU')
plt.title("Activation Functions")
plt.xlabel("Input")
plt.ylabel("Output")
plt.grid(True)
plt.legend()
plt.show()