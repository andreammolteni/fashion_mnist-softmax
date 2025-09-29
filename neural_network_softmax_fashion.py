import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Normalization of the input
x_train = x_train.astype(np.float32) / 255.0
x_test  = x_test.astype(np.float32) / 255.0

# Images flatten
x_train = x_train.reshape(-1, 784).T
x_test  = x_test.reshape(-1, 784).T

# Converting labels into vectors 
def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y].reshape(-1, num_classes)
y_train = one_hot(y_train, 10).T
y_test  = one_hot(y_test, 10).T

# PARAMETERS OF THE NETWORK
N=3              # number of layers
ns=[784,30,10]   # number of neurons
E=30             # number of epochs
n=0.1            # learning rate
m=15             # dimension of each mini-batch
l=1e-3

# WEIGHTS AND BIAS
W=[np.random.normal(size=(ns[1],ns[0])),np.random.normal(size=(ns[2],ns[1]))]
b=[np.random.normal(size=(ns[1],1)),np.random.normal(size=(ns[2],1))]

# FUNCTIONS
def sigmoid(z):
    return 1/(1+np.exp(-z))

def der_sig(z):
    s=sigmoid(z)
    return s*(1-s)

def softmax(z):
    e = np.exp(z - np.max(z, axis=0, keepdims=True))
    return e / e.sum(axis=0, keepdims=True)
    
    
def create_batches(x,y,m): 
    return [ (x[:,i:i+m],y[:,i:i+m])  for i in range(0,x.shape[1] - x.shape[1] % m,m)]  
    
def feedforward(act,w,b,k):
    z=w @ act + b
    if k == N-2:  # k == 1
        act = softmax(z)
    else:
        act = sigmoid(z)
    return z,act

def backpropagation(k,gradb,gradw):
    b[k] -=(n/m)*np.sum(gradb,axis=1,keepdims=True)
    W[k] -=(n/m)*gradw + ((n*l)/(x_train.shape[1]))*W[k]
    
def log_likelihood(a,y):
    eps = 1e-15
    a = np.clip(a, eps, 1.0 - eps)
    return np.mean(np.sum(-y * np.log(a), axis=0))

def accuratezza(x,y):
    c=0
    for i in range(x.shape[1]):
        if np.argmax(x[:,i])==np.argmax(y[:,i]):
            c+=1
    p = (c*100)/x.shape[1]
    return p

e=np.zeros(shape=(E*(60000//m),1))
ac_test=np.zeros(shape=(E,1))
ac_train=np.zeros(shape=(E,1))
delta=[np.zeros(shape=(ns[1],m)),np.zeros(shape=(ns[2],m))]

for j in range(E): # FOR ON THE EPOCHS     
    indices = np.arange(x_train.shape[1])
    np.random.shuffle(indices)
    x_train_s = x_train[:,indices]
    y_train_s = y_train[:,indices]
    batches = create_batches(x_train_s,y_train_s,m)
    
    for i,(x_batch,y_batch) in enumerate(batches): # FOR ON THE BATCHES
        
        gradb=[np.zeros(shape=(ns[1],m)),np.zeros(shape=(ns[2],m))]
        gradw=[np.zeros_like(W[0]),np.zeros_like(W[1])]
        # FEEDFORWARD
        for k in range(N-1):
            if k==0:
                act = x_batch
            z,act = feedforward(act,W[k],b[k],k)
            if k==0:
                att=act
                z0=z
        
        der = der_sig(z0) 
        delta[1] = act - y_batch 
        delta[0] = (W[1].T @ delta[1]) * der 
        
        # BACKPROPAGATION    
        gradb[1] += delta[1]                  
        gradw[1] += delta[1] @ att.T               
        gradb[0] += delta[0]                       
        gradw[0] += delta[0] @ x_batch.T               
        
        backpropagation(1,gradb[1],gradw[1])
        backpropagation(0,gradb[0],gradw[0])      
        
        e[j*len(batches)+i]=log_likelihood(act,y_batch)        
    
    for k in range(N-1):
        if k==0:
            Act=np.squeeze(x_test)
        Z,Act = feedforward(Act,W[k],b[k],k)
    ac_test[j]= accuratezza(Act,y_test)
    
    for k in range(N-1):
        if k==0:
            Act=np.squeeze(x_train)
        Z,Act = feedforward(Act,W[k],b[k],k)
    ac_train[j]=accuratezza(Act,y_train) 
        


batches=np.arange(len(e))
fig, ax = plt.subplots()
def mean_m(vettore, k):
    v = np.array(vettore, dtype=float)
    risultato = []
    for i in range(len(v)):
        inizio = max(0, i - k)
        risultato.append(v[inizio:i+1].mean())
    return np.array(risultato)
v = [1,2,3,4,5]
ax.plot(batches, mean_m(e,600))
ax.set_xlabel('Batches')
ax.set_ylabel('Error')
plt.savefig("plots/loss.png")
plt.show()

epochs=np.arange(len(ac_test))
fig,ax=plt.subplots()
ax.plot(epochs, ac_test,color='red',label='test')
ax.plot(epochs,ac_train,color='green',label='train')
ax.legend()
plt.savefig("plots/accuracy.png")
plt.show()

