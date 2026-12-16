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
        super().__init__() ### running the step of the parent class for keeping the internal weights 
        ## we need this 1st else the pytorch can't register the network coming next 
        self.msg_size = msg_size ## msg size storing on the model we need it later 
        self.edge_net = mlp(6 , hidden , msg_size) ### the 6 will be explained laterrrr and the msg size and those 16 outputs are the msg of what j does to i 
        self.node_net = mlp( 1 + msg_size , hidden , 3) ## 17 : 16 of the msg and 1 of the the mass of the i body 
        #### that 3 is the acc of the body i (x, y, z)

    def forward(self , pos , mass) : 
        N = len(pos) ## the N is the bn of bodies 
        B = pos[0].shape[0] ### nb of examples in the batch

        messages = [[None] * N for _ in range(N)] ### grid of empty slots N*N this slot will hold the msg from j to i so we compare them later
        acc = [] ## a list to collect each body acc
        for i in range (N) : ### i is being pulled 
            total = torch.zeros(B , self.msg_size)  ### is the i body running sum of incoming messages starting at zero
            for j in range(N) : ### body j is pulling 
                if i == j : 
                    continue  ### obvsly a body doesn't send a msg to itslef 

                arrow = pos[j] - pos[i] ## the starting point of the starting of the arrow is i

                dist = torch.sqrt((arrow ** 2).sum(dim = -1 , keepdim =True)) ### the distance the dim = -1 means add along with the last axis keepdim keeps the shape (B , 1)
                pair = torch.cat([arrow , dist , mass[i] , mass[j]] , dim = True) ### the cat will glue like all the pieces arrow dist ... and this is the expected input for the edge network this is 3+1+1+1 = 6 numbersss 
                messages[i][j] = self.edge_net(pair) ### the pair body will go to the edge and the out put is a msg that say the rs between the 2 pairs
                total = total + messages[i][j] ### adding the msgs up 

            node_input = torch.cat([mass[i] , total] , dim = -1) ### we r having 17 numbers here 
            acc.append(self.node_net(node_input)) ### now the node net is turning those 17 into 3 for the acceleration of the body i and all of this is added to the list acc

        return torch.stack(acc) , messages ### now the acc is a list of the acc of n bodies that stack is combining those acc into a tensor (array of numbers that could be trained)and we will be returning also all the saved msgs 





