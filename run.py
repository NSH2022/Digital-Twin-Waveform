import torch
import networkx as nx
from torch_geometric.loader import dataloader as DL
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
import logging 
import os
import mlflow.pytorch
import argparse
import lightning as L
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

from dataset import *
from nets import *
from utils import *

torch.multiprocessing.set_sharing_strategy('file_system')
logging.basicConfig( format='%(asctime)s %(levelname)-8s %(message)s',level=logging.INFO, datefmt='%Y-%m-%d %H:%M:%S')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _get_model(net, MODULE_PARAMS):
    if net=='GATConv':
            return GATConv(MODULE_PARAMS)
    if net=='GCNConv':
        return GCNConv(MODULE_PARAMS)
    if net=='SAGEConv':
        return SAGEConv(MODULE_PARAMS)
    if net=='GATConv_multilayer':
        return GATConv_multilayer(MODULE_PARAMS)
    if net=="GATConv_WO_Attention":
        return GATConv_WO_Attention(MODULE_PARAMS)



        
def train(model, train_dataloader, val_dataloader, tracking_uri):
    
    early_stop_callback = EarlyStopping(monitor="train_loss", mode="min", min_delta=0.000, patience=3, verbose=False, check_on_train_epoch_end=5)
    trainer = L.Trainer(accelerator="cpu", devices= NO_CPUs, callbacks=[early_stop_callback], log_every_n_steps=1, max_epochs=30)
    
    mlflow.set_tracking_uri(f"{os.getcwd()}/mlflow_logs/mlruns")
    mlflow.pytorch.autolog(log_every_n_epoch=1, log_every_n_step=1)
    with mlflow.start_run(run_name="logs") as run:
        run_id=run.info.run_id
        trainer.fit(model, train_dataloader, val_dataloader)
        # mlflow.pytorch.save_model(model, f"models/model")
    logging.info("Model saved, logs recorded")
    return run_id


    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--EXP', default='EXIT', help='EXIT or INFLOW')
    parser.add_argument('--NET', default = 'GATConv')
    parser.add_argument('--DS', default='RAND', help='REAL or RAND')
    args = parser.parse_args()
    EXP = args.EXP
    DS = args.DS
    NET = args.NET
    SEQ_LENGTH= 80
    BATCH_SIZE= 20
    LEARNING_RATE = 1e-5
    NUM_Heads = 2
    NUM_LAYERS = 2
    HIDDEN_SIZE = 50
    DROPOUT = 0.1
    NO_CPUs = 1 # change according to your available resources
    NO_GPUs = 1 # change according to your available resources
    
    ISC_PROCESS_PATH_REAL='./data/REAL/EXIT/'
    SEG_PROCESS_PATH_REAL='./data/REAL/INFLOW/'
    ISC_PROCESS_PATH_RAND='./data/RAND/EXIT/'
    SEG_PROCESS_PATH_RAND='./data/RAND/INFLOW/'

    ###################################### load graph dataset(EXP) ########################################
    logging.info("Loading Graph Dataset...")
    ISC_PROCESS_PATH = ISC_PROCESS_PATH_REAL if DS=="REAL" else ISC_PROCESS_PATH_RAND
    SEG_PROCESS_PATH = SEG_PROCESS_PATH_REAL if DS=="REAL" else SEG_PROCESS_PATH_RAND
    exp_dataset = Graph_Dataset(ISC_PROCESS_PATH) if EXP=="EXIT" else Graph_Dataset(SEG_PROCESS_PATH)
    dataset = train_val_dataset(exp_dataset, val_split=0.20)
    train_dataloader = DL.DataLoader(dataset['train'], batch_size=BATCH_SIZE, shuffle=False, num_workers = NO_CPUs)
    val_dataloader = DL.DataLoader(dataset['val'], batch_size=BATCH_SIZE, shuffle=False, num_workers = NO_CPUs)
    
    ###################################### select the model (NET) ##########################################
    MODULE_PARAMS = {
                'hidden_size' : HIDDEN_SIZE,
                'output_size' : exp_dataset[0].x.shape[0],
                'seq_length': SEQ_LENGTH,
                'learning_rate' : LEARNING_RATE,
                'num_heads': NUM_Heads,
                'dropout' : DROPOUT, 
                'batch_size': BATCH_SIZE, 
                'num_layers': NUM_LAYERS}
    model = _get_model(NET, MODULE_PARAMS)
    
    #################################### train the model r##################################################
    logging.info("-------------------------------------------------------------------------------------------------------")
    logging.info(f"Training the '{NET}' Digital Twin for the '{EXP}' Experiment on Dataset '{DS}'")  
    logging.info("-------------------------------------------------------------------------------------------------------")
    tracking_uri = f"{os.getcwd()}/mlflow_logs/mlruns"
    run_id =train(model, train_dataloader, val_dataloader, tracking_uri)
    # traine_model = mlflow.pytorch.log_model(model, f"models/model")
    
    ###################################### plot common lane connectivity(EXP) ###############################
    Plot_intersection_connectivity() if EXP=='EXIT' else plot_segment_connectivity()
    
    ###################################### store error values in csv files ##################################
    print_auto_logged_info(tracking_uri, run_id, EXP)
   
    ###################################### plot real vs predicted waveforms #################################
    plot_outflow_waveforms_intersection(model.to(device), val_dataloader) if EXP=='EXIT' else plot_outflow_waveforms_segment(model.to(device), val_dataloader)

    
 
    
    


 


