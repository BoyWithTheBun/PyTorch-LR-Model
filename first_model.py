import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

#agnostic device code, it'll use a GPU if it's available
device = "cuda" if torch.cuda.is_available( ) else "cpu"

print(f"using device: {device}")

weight = 0.7
bias = 0.3

start = 0 
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim = 1)
y = weight*X + bias

train_split = int(0.8*len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X [train_split:], y[train_split:]


def plot_prediction(train_data=X_train, train_labels=y_train, 
                    test_data=X_test, test_labels=y_test, predictions=None):

    plt.figure(figsize=(10,7))
    plt.scatter(train_data, train_labels, c="b", s=4, label="Training Data")
    plt.scatter(test_data, test_labels, c="y", s=4, label="Test Data")
    
    if predictions is not None:
        plt.scatter(test_data, predictions, c="r", s=4, label="Predictions")

    plt.legend(prop={"size":14})





## This class makes random weights and biases, runs it through the regression equation (mx +b),
# and tries to approximate to the actual weight and Biases, through gradient descent algorithms
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1, requires_grad = True, dtype = torch.float)) #gradient decsent 
        self.bias = nn.Parameter(torch.randn(1, requires_grad = True, dtype = torch.float)) #nn.Parameter automatically makes it a parameter to approx

    ## OR WE COULD USE this to automatically us PyTorch to create the parameters, useful for a fuck ton of parameters
    #self.linear_layer = nn.Linear(in_features = 1, out_features =1)
    #def forward (self, x: torch.Tensor) -> torch.Tensor:
        #return sel.linear_layer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.weights *x + self.bias
        

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)


##calling the regession model
model_0 = LinearRegressionModel()
epoch_count = []
loss_values = []
test_loss_values = []

print(model_0.state_dict())

##loss function
loss_fn = nn.L1Loss()

##Optimizer (stochastic gradient descent, which takes absolute means of how far off it is)
#(adjusting parameters by 0.01)
optimizer = torch.optim.SGD(params = model_0.parameters(), lr = 0.001) ##learning rate: the most important hyperparameter, the smaller it is the more precise

##testing and training loops
epochs = 2000
print(model_0(X_test))

for epoch in range(epochs):
     model_0.train() ##training mode

     y_pred = model_0(X_train) #forward pass

     ##use the train variables to train so we compare to test variables
     loss = loss_fn(y_pred, y_train)

    ## Optimizer zero grad, zeroing the optimizer gradient cause the optimizer collects gradients
     optimizer.zero_grad()

    ## backpropagation, computes gradient of every parameter that need_gradient = true
     loss.backward()

    ## gradient descent, take a "step" on the gradient slope until 0
     optimizer.step()


     with torch.inference_mode():
          test_pred = model_0(X_test)

          test_loss = loss_fn(test_pred, y_test)
     
     if epoch%10 == 0:
        epoch_count.append(epoch)
        loss_values.append(loss)
        test_loss_values.append(test_loss)
        print(f"Epoch: {epoch} | Test: {loss} | Test loss: {test_loss}")



 ##with torch.inference_mode():  ##inference mode turns of gradients, less memory usage but inaccurate predicts
  ##   y_preds = model_0(X_test)

print(model_0.state_dict())
print(f"Loss: {loss}")

with torch.inference_mode():
     y_preds_new = model_0(X_test)

print(y_preds_new)
print(y_test)

plt.plot(epoch_count, np.array(torch.tensor(loss_values).numpy()), label = "Train loss")
plt.plot(epoch_count, test_loss_values, label = "Test loss")
plt.title("Training and test loss curves")
plt.xlabel("Loss")
plt.ylabel("Epochs")
plt.legend()
plt.show()

plot_prediction(predictions=y_preds_new)

plt.show()


MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents = True, exist_ok =True)
MODEL_NAME = "Test_Save.pt"
MODEL_SAVE_PATH = MODEL_PATH/MODEL_NAME

torch.save(obj = model_0.state_dict(), f =MODEL_SAVE_PATH)
    

#loading ina new model that has the same training as our old model
loaded_model_0 = LinearRegressionModel()

print(loaded_model_0.state_dict())

loaded_model_0.load_state_dict(torch.load(f = MODEL_SAVE_PATH)) 
print(loaded_model_0.state_dict())

loaded_model_0.eval()
with torch.inference_mode():
     loaded_preds = loaded_model_0(X_test)

print(loaded_model_0.state_dict())
