import numpy as np

def generate_linear_data(n=100):
    "Genrats linear related x and y data with random gaussian model"
    X=np.random.randn(n,2)
    y=(X[:,0]+X[:,1]>0).astype(int)

    return X ,y

