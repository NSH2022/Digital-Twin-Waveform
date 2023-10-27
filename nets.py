import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Parameter, Linear, AvgPool1d
from torch import optim
import lightning as L
from torch import Tensor
import torch.nn as nn
from torch_geometric.nn import GAE
from utils import *
from layers import *
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



class GATConv(L.LightningModule):
    def __init__(self, MODULE_PARAMS):
        super(GATConv, self).__init__()
        self.batch_size = MODULE_PARAMS['batch_size']
        self.model = GAE(GAT_Encoder(MODULE_PARAMS)).to(device)
        self.LR = MODULE_PARAMS["learning_rate"]
        
        
    def forward(self, batch_sample):
        out = []
        for item in range(len(batch_sample)):
            data = batch_sample[item]
            x, edge_index, edge_attr = data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
            out_data, self.w = self.model(x, edge_index, edge_attr)
            out.append(out_data)
        return torch.stack(out, dim=0)
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr = self.LR)
        return optimizer
    

    def training_step(self, batch, batch_idx):
        output = self.forward(batch)
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        return loss
    

    def validation_step(self, batch, batch_idx):
        output = self.forward(batch)
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        MSE = nn.MSELoss()(output, y)
        MAE = nn.L1Loss()(output, y)
        RMSE = RMSELoss(output, y)
        agg_10 = AvgPool1d(kernel_size =2, stride=2, count_include_pad= False)
        MAE_10 = nn.L1Loss()(agg_10(output), agg_10(y))*2
        RMSE_10 = RMSELoss(agg_10(output), agg_10(y))*2
        agg_15 = AvgPool1d(kernel_size =3, stride=3, count_include_pad= False)
        MAE_15 = nn.L1Loss()(agg_15(output), agg_15(y))*3
        RMSE_15 = RMSELoss(agg_15(output), agg_15(y))*3
        agg_20 = AvgPool1d(kernel_size =4, stride=4, count_include_pad= False)
        MAE_20 = nn.L1Loss()(agg_20(output), agg_20(y))*4
        RMSE_20 = RMSELoss(agg_20(output), agg_20(y))*4
        self.log("valid_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_squared_error_5s", MSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_5s", MAE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_10s", MAE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_15s", MAE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_20s", MAE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_5s", RMSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_10s", RMSE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_15s", RMSE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_20s", RMSE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)

  

class GCNConv(L.LightningModule):
    def __init__(self, MODULE_PARAMS):
        super(GCNConv, self).__init__()
        self.batch_size = MODULE_PARAMS['batch_size']
        self.model = GAE(GCN_Encoder(MODULE_PARAMS)).to(device)
        self.LR = MODULE_PARAMS["learning_rate"]
        
        
    def forward(self, batch_sample):
        out = []
        for item in range(len(batch_sample)):
            data = batch_sample[item]
            x, edge_index, edge_attr = data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
            out_data = self.model(x, edge_index, edge_attr)
            out.append(out_data)
        return torch.stack(out, dim=0) 
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr = self.LR)
        return optimizer
    

    def training_step(self, batch, batch_idx):
        out = self.forward(batch)
        det = batch[0].x.size(0)
        output = out[:,:det,:]
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        return loss
    

    def validation_step(self, batch, batch_idx):
        out = self.forward(batch)
        det = batch[0].x.size(0)
        output = out[:,:det,:]
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        MSE = nn.MSELoss()(output, y)
        MAE = nn.L1Loss()(output, y)
        RMSE = RMSELoss(output, y)
        agg_10 = AvgPool1d(kernel_size =2, stride=2, count_include_pad= False)
        MAE_10 = nn.L1Loss()(agg_10(output), agg_10(y))*2
        RMSE_10 = RMSELoss(agg_10(output), agg_10(y))*2
        agg_15 = AvgPool1d(kernel_size =3, stride=3, count_include_pad= False)
        MAE_15 = nn.L1Loss()(agg_15(output), agg_15(y))*3
        RMSE_15 = RMSELoss(agg_15(output), agg_15(y))*3
        agg_20 = AvgPool1d(kernel_size =4, stride=4, count_include_pad= False)
        MAE_20 = nn.L1Loss()(agg_20(output), agg_20(y))*4
        RMSE_20 = RMSELoss(agg_20(output), agg_20(y))*4
        self.log("valid_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_squared_error_5s", MSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_5s", MAE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_10s", MAE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_15s", MAE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_20s", MAE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_5s", RMSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_10s", RMSE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_15s", RMSE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_20s", RMSE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)


                  
class SAGEConv(L.LightningModule):
    def __init__(self, MODULE_PARAMS):
        super(SAGEConv, self).__init__()
        self.batch_size = MODULE_PARAMS['batch_size']
        self.model = GAE(SAGE_Encoder(MODULE_PARAMS)).to(device)
        self.LR = MODULE_PARAMS["learning_rate"]
        
    def forward(self, batch_sample):
        out = []
        for item in range(len(batch_sample)):
            data = batch_sample[item]
            x, edge_index, edge_attr = data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
            out_data = self.model(x, edge_index, edge_attr)
            out.append(out_data)
        return torch.stack(out, dim=0) 
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr = self.LR)
        return optimizer
    

    def training_step(self, batch, batch_idx):
        out = self.forward(batch)
        det = batch[0].x.size(0)
        output = out[:,:det,:]
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        return loss
    

    def validation_step(self, batch, batch_idx):
        out = self.forward(batch)
        det = batch[0].x.size(0)
        output = out[:,:det,:]
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        MSE = nn.MSELoss()(output, y)
        MAE = nn.L1Loss()(output, y)
        RMSE = RMSELoss(output, y)
        agg_10 = AvgPool1d(kernel_size =2, stride=2, count_include_pad= False)
        MAE_10 = nn.L1Loss()(agg_10(output), agg_10(y))*2
        RMSE_10 = RMSELoss(agg_10(output), agg_10(y))*2
        agg_15 = AvgPool1d(kernel_size =3, stride=3, count_include_pad= False)
        MAE_15 = nn.L1Loss()(agg_15(output), agg_15(y))*3
        RMSE_15 = RMSELoss(agg_15(output), agg_15(y))*3
        agg_20 = AvgPool1d(kernel_size =4, stride=4, count_include_pad= False)
        MAE_20 = nn.L1Loss()(agg_20(output), agg_20(y))*4
        RMSE_20 = RMSELoss(agg_20(output), agg_20(y))*4
        self.log("valid_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_squared_error_5s", MSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_5s", MAE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_10s", MAE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_15s", MAE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_20s", MAE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_5s", RMSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_10s", RMSE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_15s", RMSE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_20s", RMSE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        
        
        

class GATConv_multilayer(L.LightningModule):
    def __init__(self, MODULE_PARAMS):
        super(GATConv_multilayer, self).__init__()
        self.batch_size = MODULE_PARAMS['batch_size']
        self.model = GAE(GAT_Encoder_multilayer(MODULE_PARAMS)).to(device)
        self.LR = MODULE_PARAMS["learning_rate"]
        
        
    def forward(self, batch_sample):
        out = []
        for item in range(len(batch_sample)):
            data = batch_sample[item]
            x, edge_index, edge_attr = data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
            out_data, self.w = self.model(x, edge_index, edge_attr)
            out.append(out_data)
        return torch.stack(out, dim=0)
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr = self.LR)
        return optimizer
    

    def training_step(self, batch, batch_idx):
        output = self.forward(batch)
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        return loss
    

    def validation_step(self, batch, batch_idx):
        output = self.forward(batch)
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        MSE = nn.MSELoss()(output, y)
        MAE = nn.L1Loss()(output, y)
        RMSE = RMSELoss(output, y)
        agg_10 = AvgPool1d(kernel_size =2, stride=2, count_include_pad= False)
        MAE_10 = nn.L1Loss()(agg_10(output), agg_10(y))*2
        RMSE_10 = RMSELoss(agg_10(output), agg_10(y))*2
        agg_15 = AvgPool1d(kernel_size =3, stride=3, count_include_pad= False)
        MAE_15 = nn.L1Loss()(agg_15(output), agg_15(y))*3
        RMSE_15 = RMSELoss(agg_15(output), agg_15(y))*3
        agg_20 = AvgPool1d(kernel_size =4, stride=4, count_include_pad= False)
        MAE_20 = nn.L1Loss()(agg_20(output), agg_20(y))*4
        RMSE_20 = RMSELoss(agg_20(output), agg_20(y))*4
        self.log("valid_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_squared_error_5s", MSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_5s", MAE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_10s", MAE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_15s", MAE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_20s", MAE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_5s", RMSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_10s", RMSE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_15s", RMSE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_20s", RMSE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)


        
        
class GATConv_WO_Attention(L.LightningModule):
    def __init__(self, MODULE_PARAMS):
        super(GATConv_WO_Attention, self).__init__()
        self.batch_size = MODULE_PARAMS['batch_size']
        self.model = GAE(GAT_Encoder_WO_Attention(MODULE_PARAMS)).to(device)
        self.LR = MODULE_PARAMS["learning_rate"]
        
        
    def forward(self, batch_sample):
        out = []
        for item in range(len(batch_sample)):
            data = batch_sample[item]
            x, edge_index, edge_attr = data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
            out_data, self.w = self.model(x, edge_index, edge_attr)
            out.append(out_data)
        return torch.stack(out, dim=0)
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr = self.LR)
        return optimizer
    

    def training_step(self, batch, batch_idx):
        output = self.forward(batch)
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        return loss
    

    def validation_step(self, batch, batch_idx):
        output = self.forward(batch)
        y = torch.cat([batch[i].y.unsqueeze(0) for i in range(len(batch))], 0).to(device)
        loss = torch.nn.functional.mse_loss(output, y)
        MSE = nn.MSELoss()(output, y)
        MAE = nn.L1Loss()(output, y)
        RMSE = RMSELoss(output, y)
        agg_10 = AvgPool1d(kernel_size =2, stride=2, count_include_pad= False)
        MAE_10 = nn.L1Loss()(agg_10(output), agg_10(y))*2
        RMSE_10 = RMSELoss(agg_10(output), agg_10(y))*2
        agg_15 = AvgPool1d(kernel_size =3, stride=3, count_include_pad= False)
        MAE_15 = nn.L1Loss()(agg_15(output), agg_15(y))*3
        RMSE_15 = RMSELoss(agg_15(output), agg_15(y))*3
        agg_20 = AvgPool1d(kernel_size =4, stride=4, count_include_pad= False)
        MAE_20 = nn.L1Loss()(agg_20(output), agg_20(y))*4
        RMSE_20 = RMSELoss(agg_20(output), agg_20(y))*4
        self.log("valid_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_squared_error_5s", MSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_5s", MAE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_10s", MAE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_15s", MAE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_mean_absolute_error_20s", MAE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_5s", RMSE, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_10s", RMSE_10, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_15s", RMSE_15,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)
        self.log("valid_root_mean_squred_error_20s", RMSE_20,on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=self.batch_size)


        
