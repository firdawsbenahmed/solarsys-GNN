import torch 
import torch.nn as nn 


#### the helper  that builds a small network 

def mlp(n_in , n_hidden , n_out) : 
    return nn.Sequential(
        nn.Linear(n_in , n_hidden), nn.ReLU(),
        nn.Linear(n_hidden , n_hidden) , nn.ReLU(),
        nn.Linear(n_hidden , n_out),
    )
### the gnn needs to mini networks one for pairs and the other for the bodies 
class GNN(nn.Module): ### here the networks are created
    ### model is paytorch base class for models for tracking the learnable weights inside
    def __init__(self , msg_size=16 , hidden = 64) : ### 64 width of the hidden layers and 16 hw many numbers the msg has
        super().__init__()
        self.msg_size = msg_size
        self.edge_net = mlp(6 , hidden , msg_size)
        self.node_net = mlp( 1 + msg_size , hidden , 3)