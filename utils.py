import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
from tabulate import tabulate
import math
import matplotlib.pyplot as plt
import random
import math
import csv
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.utils import to_networkx
import pickle
import mlflow
import logging
logging.basicConfig( format='%(asctime)s %(levelname)-8s %(message)s',level=logging.INFO, datefmt='%Y-%m-%d %H:%M:%S')




def load(fileName):
    with open(fileName + '.pkl', 'rb') as f:
        return pickle.load(f)

def save(file, name):
    with open(name + '.pkl', 'wb') as f:
        pickle.dump(file, f, pickle.HIGHEST_PROTOCOL)
    
def train_val_dataset(dataset, val_split=0.20):
    train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=val_split)
    datasets = {}
    datasets['train'] = Subset(dataset, train_idx)
    datasets['val'] = Subset(dataset, val_idx)
    return datasets

def Get_ISC_Generic_Topology(EDGE_NAME):
    set_items=set()
    for i in range(len(EDGE_NAME )):
        set_items.update(set(EDGE_NAME [i]))
    mapping = dict(list(zip(sorted(set_items),range(len(set_items))))) 
    edge_idx = []
    for item in EDGE_NAME:
        edge_idx.append(tuple(map(lambda n:mapping[n], item)))
    edge_idx = torch.tensor(edge_idx).T
    return edge_idx, mapping

def Get_SEG_Generic_Topology(EDGE_NAME, LANE_NAME , dir_):
    INP_dets = LANE_NAME[dir_]['INPUT']
    OUT_dets = LANE_NAME[dir_]['OUTPUT']
    set_items = OUT_dets+INP_dets

    mapping = {set_items[i]:i for i in range(len(set_items))}

    edge_idx = []
    for item in EDGE_NAME[dir_]:
        edge_idx.append(tuple(map(lambda n:mapping[n], item)))
    edge_idx = torch.tensor(edge_idx).T
    return edge_idx, mapping

def create_supragraph_edgelist(edge_idx_dic):
    '''create supragraph edge list containing both in-layer and pillar edges'''
    pillar_edgelist_1, pillar_edgelist_2 = [], []
    num_layers = len(edge_idx_dic.keys())
    N = int(torch.max(edge_idx_dic["LG16"])+1)
    pillar_edgelist_1, pillar_edgelist_2 = [], []
    for i in range(num_layers):
        for j in range(num_layers):
            if i==j:
                continue
            pillar_edgelist_1.extend(list(range(i * N, (i + 1) * N)))
            pillar_edgelist_2.extend(list(range(j * N, (j + 1) * N)))


    pillar_edge_idx = torch.stack((torch.tensor(pillar_edgelist_1), torch.tensor(pillar_edgelist_2)))
    in_layer_edge_idx = torch.cat((edge_idx_dic["LG25"], edge_idx_dic["LG16"]+9, edge_idx_dic["LG38"]+(2*9), edge_idx_dic["LG47"]+(3*9)), 1)
    supra_edge_idx = torch.cat((pillar_edge_idx, in_layer_edge_idx), dim=1)
    return supra_edge_idx

def window_aggregate(batch, width):
    arr = torch.Tensor()
    for i in range(0, math.floor(len(batch)/width)):
        step = i*width
        arr = torch.hstack([arr,batch[step:step+width].sum()])
    return arr
    

    
def RMSELoss(yhat,y):
    return torch.sqrt(torch.mean((yhat-y)**2))


def Plot_intersection_connectivity():
    ISC_EDGE_NAME = load("helperfiles/ISC_EDGE_NAME")
    
    edge_name = ISC_EDGE_NAME
    G = nx.DiGraph() 
    G.add_edges_from(edge_name)
    INPUT = [s for s,r in edge_name]
    fig = plt.figure(1, figsize=(15, 20), dpi=80)
    nx.draw_networkx(G, pos = nx.drawing.layout.bipartite_layout(G, INPUT), width = 1, font_size=12, node_size=1000)
    plt.title(f'Generic Topology of an intersection')
    plt.savefig(f"results/Generic_Topology_EXIT.jpg")
    logging.info("Topology plot is done")

def plot_segment_connectivity():
    SEG_LANE_NAME = load("helperfiles/SEG_LANE_NAME")
    list_1= SEG_LANE_NAME['LG25']['OUTPUT']
    list_2=SEG_LANE_NAME['LG25']['INPUT']
    edge_name = []
    for i in range(len(list_1)):
        for j in range(len(list_2)):
            edge_name.append((list_1[i], list_2[j]))
    G = nx.DiGraph() 
    G.add_edges_from(edge_name)
    INPUT = [s for s,r in edge_name]
    fig = plt.figure(1, figsize=(15, 20), dpi=80)
    nx.draw_networkx(G, pos = nx.drawing.layout.bipartite_layout(G, INPUT), width = 1, font_size=12, node_size=1000)
    plt.title(f'Generic Topology of an intersection')
    plt.savefig(f"results/Generic_Topology_INFLOW.jpg")
    logging.info("Topology plot is done")
    
    
def print_auto_logged_info(tracking_uri, run_id, EXP):
    mlflow_client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    run_data_dict = mlflow_client.get_run(run_id).data.to_dictionary()
    with open(f"results/error_values_{EXP}.csv", 'w') as csv_file:  
        writer = csv.writer(csv_file)
        for key, value in run_data_dict['metrics'].items():
            writer.writerow([key, value]) 
    logging.info("Error values computed") 
    
    
def plot_outflow_waveforms_intersection(model, val_dataloader, aggr=3):
    ISC_EDGE_NAME = load("helperfiles/ISC_EDGE_NAME")
    edge_name = ISC_EDGE_NAME 
    LANE_MAPPING = load('helperfiles/LANE_MAPPING')
    sample_val = next(iter(val_dataloader))
    outflow_lanes = list(sorted(set([d for s,d in edge_name])))
    ISC_list = ["J2", "J3", "J4", "J5","J6","J7","J8","J9"]
    ISC_index = {ISC:[] for ISC in ISC_list}
    for ISC in ISC_index:
        for i in range(len(sample_val)):
                if sample_val[i].name==ISC:
                    ISC_index[ISC].append(i)
    ISC_list_2 = {ele for ele in ISC_index if ISC_index[ele]}       
    y_act = y_pred = []
    y_act = torch.cat([sample_val[i].y.unsqueeze(0) for i in range(len(sample_val))], 0)
    y_pred = model(sample_val).detach().cpu()
    for ISC in ISC_list_2:
        y_act_ISC = y_act[ISC_index[ISC]]
        y_pred_ISC = y_pred[ISC_index[ISC]]
        dummy_outs = [k for (k,v) in LANE_MAPPING[ISC].items() if v=='' and 'OUT' in k]
        plt.rcParams.update({'font.size': 18})
        f, axarr = plt.subplots(4,3,figsize = (40,35))
        plt.subplots_adjust(top = 0.99, bottom=0.01, hspace=0.3, wspace=0.4)
        ax = []
        for row in range(4):
            ax+=list(zip(np.repeat(row, 3), range(3)))
        for i in range(len(outflow_lanes)):
            y_act_lane = y_act_ISC[:,i,:]
            y_pred_lane = y_pred_ISC[:,i,:]
            y_act_agg = [window_aggregate(y_act_lane[n,:], aggr) for n in range(len(y_act_lane))]
            y_pred_agg = [window_aggregate(y_pred_lane[n,:], aggr) for n in range(len(y_pred_lane))]   
            row = ax[i][0]
            col = ax[i][1]
            f.suptitle(f"Timeseries Waveform Modeling -- Intersection: {ISC} -- {set(dummy_outs)} lanes are dummy ", fontsize = 30, x=0.3, y=1.1)
            axarr[row,col].plot(y_pred_agg[0], 'r',label = 'predicted')
            axarr[row,col].plot(y_act_agg[0], 'g', label = 'actual')
            axarr[row,col].set_ylabel(f"Loop detector waveform")
            axarr[row,col].set_xlabel(f"Aggregated time bucket (×{aggr*5} seconds)")
            axarr[row,col].title.set_text(f"Lane: {outflow_lanes[i]}")
        plt.savefig(f"results/waveforms_EXIT_{ISC}.jpg")
        logging.info(f"Waveforms for intersection {ISC} are ploted")

def plot_outflow_waveforms_segment(model, val_dataloader, aggr=3):
        LANE_MAPPING = load('helperfiles/LANE_MAPPING')
        SEG_LANE_NAME = load("helperfiles/SEG_LANE_NAME")
        sample_val = next(iter(val_dataloader))
        NODE_NAME=[]
        for dir_ in DIR:
                INP_dets = LANE_NAME[dir_]['INPUT']
                OUT_dets = LANE_NAME[dir_]['OUTPUT']
                NODE_NAME+=OUT_dets+INP_dets
        outflow_lanes_idx=[]
        for i in range(len(NODE_NAME)):
            if "INFLOW" in NODE_NAME[i]:
                outflow_lanes_idx.append(i)
        
        outflow_lanes = SEG_LANE_NAME['LG25']['OUTPUT']
        ISC_list = ["J1", "J2", "J3", "J4", "J5","J6","J7","J8","J9"]
        ISC_index = {ISC:[] for ISC in ISC_list}
        for ISC in ISC_index:
            for i in range(len(sample_val)):
                    if sample_val[i].name==ISC:
                        ISC_index[ISC].append(i)
        ISC_list_2 = {ele for ele in ISC_index if ISC_index[ele]}       
        y_act = y_pred = []
        y_act = torch.cat([sample_val[i].y.unsqueeze(0) for i in range(len(sample_val))], 0)
        y_pred = model(sample_val).detach().cpu()
        for ISC in ISC_list_2:
            y_act_ISC = y_act[ISC_index[ISC]]
            y_pred_ISC = y_pred[ISC_index[ISC]]
            dummy_outs = [k for (k,v) in LANE_MAPPING[ISC].items() if v=='' and 'INFLOW' in k]
            plt.rcParams.update({'font.size': 18})
            f, axarr = plt.subplots(4,3,figsize = (40,35))
            plt.subplots_adjust(top = 0.99, bottom=0.01, hspace=0.3, wspace=0.4)
            ax = []
            for row in range(4):
                ax+=list(zip(np.repeat(row, 3), range(3)))
            for i in range(len(outflow_lanes_idx)):
                y_act_lane = y_act_ISC[:,outflow_lanes_idx[i],:]
                y_pred_lane = y_pred_ISC[:,outflow_lanes_idx[i],:]
                y_act_agg = [window_aggregate(y_act_lane[n,:], aggr) for n in range(len(y_act_lane))]
                y_pred_agg = [window_aggregate(y_pred_lane[n,:], aggr) for n in range(len(y_pred_lane))]   
                row = ax[i][0]
                col = ax[i][1]
                my_suptitle = f.suptitle(f"Timeseries Waveform Modeling -- Intersection: {ISC} -- {set(dummy_outs)} are ouput dummy ", fontsize = 30, x=0.3, y=1.1)
                axarr[row,col].plot(y_pred_agg[0], 'r',label = 'predicted')
                axarr[row,col].plot(y_act_agg[0], 'g', label = 'actual')
                axarr[row,col].set_ylabel(f"Loop detector waveform")
                axarr[row,col].set_xlabel(f"Aggregated time bucket (×{aggr*5} seconds)")
                axarr[row,col].title.set_text(f"Lane: {NODE_NAME[outflow_lanes_idx[i]]}")
            plt.savefig(f"results/waveforms_INFLOW_{ISC}.jpg",bbox_inches='tight',bbox_extra_artists=[my_suptitle])
            logging.info(f"Waveforms for intersection {ISC} are ploted")
            

            
