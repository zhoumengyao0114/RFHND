import warnings 
warnings.filterwarnings('ignore')
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from logger import Logger
from data_utils import  eval_acc
from dataset import load_dataset
from parse import parser_add_main_args
from dhg import Hypergraph
from model import *
from dataset import rand_train_test_idx
from HNN import *

@torch.no_grad()

def evaluate_detection(model,x, edge_index,node_i ,node_j,edge_pair,label,split_idx, criterion, eval_func, args, device):
    model.eval()
    train_idx, valid_idx, test_idx = split_idx['train'], split_idx['valid'], split_idx['test']
    y = label.to(device)
    id_logits = model(x, edge_index,node_i ,node_j,edge_pair)
    train_score = eval_func(y[train_idx], id_logits[train_idx])
    valid_score = eval_func(y[valid_idx], id_logits[valid_idx])
    test_score = eval_func(y[test_idx], id_logits[test_idx]) 
    train_out = F.log_softmax(id_logits[train_idx], dim=1)
    train_loss = criterion(train_out, y[train_idx].squeeze(1))
    valid_out = F.log_softmax(id_logits[valid_idx], dim=1)
    valid_loss = criterion(valid_out, y[valid_idx].squeeze(1))
    test_out = F.log_softmax(id_logits[test_idx], dim=1)
    test_loss = criterion(test_out, y[test_idx].squeeze(1))
    return [train_score, valid_score, test_score], [train_loss, valid_loss, test_loss]


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

### Parse args ###
parser = argparse.ArgumentParser(description='General Training Pipeline')
parser_add_main_args(parser)
args = parser.parse_args()
print(args)

fix_seed(args.seed)

if args.cpu:
    device = torch.device("cpu")
else:
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

### Load and preprocess data ###
dataset= load_dataset(args,device)
### print dataset info ###
c = dataset['labels'].max().item() + 1
d = dataset['features'].shape[1]
x = dataset['features'].to(device)
# torch.save(x , 'feature_dblp.pt') 
edge_index = dataset['edge_index'].to(device)
node_i = dataset['node_i'].to(device)
node_j = dataset['node_j'].to(device)
edge_pair= dataset['edge_pair'].to(device)
if len(dataset['labels'].shape) == 1:
    dataset['labels'] = dataset['labels'].unsqueeze(1)
label = dataset['labels'].to(device)
# torch.save(label , 'label_dblp.pt') 
#split
split_idx_lst = []
for run in range(args.runs):
    split_idx = rand_train_test_idx(
        dataset['labels'], train_prop=args.train_prop, valid_prop=args.valid_prop)
    split_idx_lst.append(split_idx)
   

### Training loop ###
logger = Logger(args.runs, args)
for run in range(args.runs):
    print(run)
    model = HGNN(d, c, args)
## loss function ###
    criterion = nn.NLLLoss()
### metric for classification ###
    eval_func = eval_acc
    model.train()
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    # model.reset_parameters()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    CosineLR = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = args.epochs, eta_min=1e-6)
#     scheduler = torch.optim.lr_scheduler.LinearLR(
#     optimizer,
#     start_factor=1.0, 
#     end_factor=0.1,   
#     total_iters=80    
# )
    # scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95) 
    
    split_idx = split_idx_lst[run]
    for epoch in range(args.epochs):
        model.train()
        output = model(x, edge_index,node_i ,node_j,edge_pair)
        train_in_idx= split_idx['train'].to(device)
        pred_in = F.log_softmax(output[train_in_idx], dim=1)
        train_loss = criterion(pred_in, label[train_in_idx].squeeze(1).to(device))
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
        CosineLR.step()
        # scheduler.step()
        if epoch % args.display_step == 0:
            acc_res, loss_res = evaluate_detection(model, x, edge_index,node_i ,node_j,edge_pair,label,split_idx,criterion, eval_func, args, device)
            print(f'Epoch: {epoch:03d}, '
                      f'Train Loss: {loss_res[0]:.4f}, '
                      f'Valid Loss: {loss_res[1]:.4f}, '
                      f'Test Loss: {loss_res[2]:.4f}, '

                      f'ACCURACY: '
                      f'Train: {100 * acc_res[0]:.2f}%, '
                      f'Valid: {100 * acc_res[1]:.2f}%, '
                      f'Test: {100 * acc_res[2]:.2f}%'
                      )
                      
            logger.add_result(run, loss_res+acc_res)
        
    logger.print_statistics(run)

results = logger.print_statistics()

