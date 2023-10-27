import torch
from torch_geometric.nn import GAE, GCNConv, GATConv, SAGEConv
from torch.nn import Linear
import torch.nn as nn

from attention import scaled_dot_product_attention, AttentionHead, MultiHeadAttention
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



class Residual(nn.Module):
    def __init__(self, sublayer: nn.Module, dimension: int, dropout: float = 0.1):
        super().__init__()
        self.sublayer = sublayer
        self.dropout = nn.Dropout(dropout)

    def forward(self, *tensors):
        return tensors[0] + self.dropout(self.sublayer(*tensors))
    
    
 
    
class GAT_Encoder(nn.Module):
    def __init__(self, MODULE_PARAMS):
        super(GAT_Encoder, self).__init__()
        seq_length = MODULE_PARAMS["seq_length"]
        num_heads = MODULE_PARAMS["num_heads"]
        dropout= MODULE_PARAMS["dropout"]
        output_size = MODULE_PARAMS["output_size"]
        hidden_size = MODULE_PARAMS["hidden_size"]
        self.conv1 = GATConv(seq_length, hidden_size, add_self_loops=False, bias=True, concat=False, normalize=False, heads=2).to(device)
        self.linear1= Linear(hidden_size, seq_length)
        self.LR = MODULE_PARAMS["learning_rate"]
        att_size = max(seq_length // num_heads, 1)
        self.self_attention_det = Residual(
                MultiHeadAttention(num_heads, seq_length, att_size),
                dimension = seq_length,
                dropout = dropout,
            ).to(device)

        
    def forward(self, x, edge_index, edge_attr):
        x = x.unsqueeze(0) 
        x = self.self_attention_det(x, x, x)
        e = edge_attr.to(device) 
        x = x.squeeze(0).to(device)
        x,w = self.conv1(x=x, edge_index=edge_index, edge_attr=e, return_attention_weights=True)
        x = torch.relu(x) 
        x = self.linear1(x)
        x = torch.relu(x)
        return x,w
    


class GAT_Encoder_multilayer(nn.Module):
    def __init__(self, MODULE_PARAMS):
        super(GAT_Encoder_multilayer, self).__init__()
        seq_length = MODULE_PARAMS["seq_length"]
        num_heads = MODULE_PARAMS["num_heads"]
        dropout= MODULE_PARAMS["dropout"]
        output_size = MODULE_PARAMS["output_size"]
        hidden_size = MODULE_PARAMS["hidden_size"]
        self.conv1 = GATConv(seq_length, hidden_size, add_self_loops=False, bias=True, concat=False, normalize=False, heads=2).to(device)
        self.conv2 = GATConv(seq_length, hidden_size, add_self_loops=False, bias=True, concat=False, normalize=False, heads=2).to(device)
        self.linear1= Linear(hidden_size, seq_length)
        self.linear2= Linear(hidden_size, seq_length)
        self.LR = MODULE_PARAMS["learning_rate"]
        att_size = max(seq_length // num_heads, 1)
        self.self_attention_det = Residual(
                MultiHeadAttention(num_heads, seq_length, att_size),
                dimension = seq_length,
                dropout = dropout,
            ).to(device)

        
    def forward(self, x, edge_index, edge_attr):
        x = x.unsqueeze(0) 
        x = self.self_attention_det(x, x, x)
        e = edge_attr.to(device) 
        x = x.squeeze(0).to(device)
        x,w = self.conv1(x=x, edge_index=edge_index, edge_attr=e, return_attention_weights=True)
        x = torch.relu(x) 
        x = self.linear1(x)
        x = torch.relu(x)
        x,w = self.conv2(x=x, edge_index=edge_index, edge_attr=e, return_attention_weights=True)
        x = torch.relu(x) 
        x = self.linear2(x) 
        x = torch.relu(x) 
        return x,w

class GCN_Encoder(nn.Module):
    def __init__(self, MODULE_PARAMS):
        super(GCN_Encoder, self).__init__()
        seq_length = MODULE_PARAMS["seq_length"]
        hidden_size = MODULE_PARAMS["hidden_size"]
        out_channels = MODULE_PARAMS["output_size"]
        self.conv1 = GCNConv(in_channels=seq_length, out_channels=hidden_size, aggr='mean', bias=True, normalize=False,improved=True, cashed=True).to(device)
        self.lin1 = Linear(hidden_size, seq_length).to(device)
        self.LR = MODULE_PARAMS["learning_rate"]
        num_heads = MODULE_PARAMS["num_heads"]
        dropout= MODULE_PARAMS["dropout"]
        
        att_size = max(seq_length // num_heads, 1)
        self.self_attention = Residual(
            MultiHeadAttention(num_heads, out_channels, att_size),
            dimension = out_channels,
            dropout = dropout,
        ).to(device)
        
    def forward(self, x, edge_index, edge_attr):
            x = x.T.unsqueeze(0) 
            x = self.self_attention(x, x, x)
            x = x.squeeze(0).T.to(device) 
            x = torch.cat((x, edge_attr[0]), 0)
            x = torch.relu(self.conv1(x, edge_index))
            x = self.lin1(x)
            x = torch.relu(x)
            return x

    

class GAT_Encoder_WO_Attention(nn.Module):
    def __init__(self, MODULE_PARAMS):
        super(GAT_Encoder_WO_Attention, self).__init__()
        seq_length = MODULE_PARAMS["seq_length"]
        num_heads = MODULE_PARAMS["num_heads"]
        dropout= MODULE_PARAMS["dropout"]
        output_size = MODULE_PARAMS["output_size"]
        hidden_size = MODULE_PARAMS["hidden_size"]
        self.conv1 = GATConv(seq_length, hidden_size, add_self_loops=False, bias=True, concat=False, normalize=False, heads=2).to(device)
        self.linear1= Linear(hidden_size, seq_length)
        self.LR = MODULE_PARAMS["learning_rate"]
        # att_size = max(seq_length // num_heads, 1)
        # self.self_attention_det = Residual(
        #         MultiHeadAttention(num_heads, seq_length, att_size),
        #         dimension = seq_length,
        #         dropout = dropout,
        #     ).to(device)

        
    def forward(self, x, edge_index, edge_attr):
        # x = x.unsqueeze(0) 
        # x = self.self_attention_det(x, x, x)
        e = edge_attr.to(device) 
        # x = x.squeeze(0).to(device)
        x = x.to(device)
        x,w = self.conv1(x=x, edge_index=edge_index, edge_attr=e, return_attention_weights=True)
        x = torch.relu(x) 
        x = self.linear1(x)
        x = torch.relu(x)
        return x,w
    
class SAGE_Encoder(nn.Module):
    def __init__(self, MODULE_PARAMS):
        super(SAGE_Encoder, self).__init__()
        seq_length = MODULE_PARAMS["seq_length"]
        hidden_size = MODULE_PARAMS["hidden_size"]
        out_channels = MODULE_PARAMS["output_size"]
        self.conv1 = SAGEConv(in_channels=seq_length, out_channels=hidden_size, aggr='mean', bias=True, normalize=False, cashed=True).to(device)
        self.lin1 = Linear(hidden_size, seq_length).to(device)
        self.LR = MODULE_PARAMS["learning_rate"]
        num_heads = MODULE_PARAMS["num_heads"]
        dropout= MODULE_PARAMS["dropout"]
        
        att_size = max(seq_length // num_heads, 1)
        self.self_attention = Residual(
            MultiHeadAttention(num_heads, out_channels, att_size),
            dimension = out_channels,
            dropout = dropout,
        ).to(device)
        
    def forward(self, x, edge_index, edge_attr):
        x = x.T.unsqueeze(0)
        x = self.self_attention(x, x, x)
        x = x.squeeze(0).T.to(device) 
        x = torch.cat((x, edge_attr[0]), 0)
        x = torch.relu(self.conv1(x, edge_index))
        x = self.lin1(x) 
        x = torch.relu(x)
        return x



    


    