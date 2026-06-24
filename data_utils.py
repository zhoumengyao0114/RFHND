from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_scatter import scatter_add
from torch_geometric.utils import add_remaining_self_loops
import torch
import torch.nn.functional as F
import numpy as np
from torch import nn
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from torch_sparse import SparseTensor


def add_hypergraph_self_loops(
    edge_index: torch.Tensor, 
    num_nodes: int,
) -> torch.Tensor:
    """
    为超图添加自环（确保所有节点都有自环，包括那些在原始edge_index中未出现的节点）
    
    参数:
        edge_index: 形状 [2, N]，第一行为节点ID (V)，第二行为超边ID (E)
        num_nodes: 图中实际的总节点数
        
    返回:
        添加自环后的新 edge_index
    """
    device = edge_index.device
    
    # 1. 获取原始边中的最大节点ID和最大超边ID
    max_node_id = num_nodes - 1  # 节点ID范围是0到num_nodes-1
    max_edge_id = edge_index[1].max().item() if edge_index.size(1) > 0 else -1
    
    # 2. 为所有节点创建自环超边（包括那些没有出现在原始edge_index中的节点）
    all_nodes = torch.arange(num_nodes, device=device)
    new_edge_ids = torch.arange(max_edge_id + 1, max_edge_id + 1 + num_nodes, device=device)
    
    # 3. 构建自环边
    self_loops = torch.stack([
        all_nodes,  # 所有节点ID
        new_edge_ids  # 对应的新超边ID
    ])
    
    # 4. 合并原始边和自环边
    return torch.cat([edge_index, self_loops], dim=1)

class MLP(nn.Module):
    def __init__(self, n_in, n_hid, n_out, n_layer, dropout):
        super().__init__()
        layers = []
        in_dims = [n_in] + [n_hid] * (n_layer - 1)
        out_dims = [n_hid] * (n_layer - 1) + [n_out]
        for (in_, out_) in zip(in_dims, out_dims):
            layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(in_, out_))          
            # layers.append(nn.GELU())
            layers.append(nn.ReLU())
        self.layers = nn.Sequential(*(layers[:-1])) 

    def reset_parameters(self):
        for m in self.layers:
            if isinstance(m, nn.Linear):
                # Xavier/Glorot initialization (常见，适合ReLU)
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                
    def forward(self, x):
        return self.layers(x)

def eval_f1(y_true, y_pred):
    acc_list = []
    y_true = y_true.detach().cpu().numpy()
    if y_pred.shape == y_true.shape:
        y_pred = y_pred.detach().cpu().numpy()
    else:
        y_pred = y_pred.argmax(dim=-1, keepdim=True).detach().cpu().numpy()

    for i in range(y_true.shape[1]):
        f1 = f1_score(y_true, y_pred, average='micro')
        acc_list.append(f1)

    return sum(acc_list)/len(acc_list)

def eval_acc(y_true, y_pred):
    acc_list = []
    y_true = y_true.detach().cpu().numpy()
    if y_pred.shape == y_true.shape:
        y_pred = y_pred.detach().cpu().numpy()
    else:
        y_pred = y_pred.argmax(dim=-1, keepdim=True).detach().cpu().numpy()

    for i in range(y_true.shape[1]):
        is_labeled = y_true[:, i] == y_true[:, i]
        correct = y_true[is_labeled, i] == y_pred[is_labeled, i]
        acc_list.append(float(np.sum(correct))/len(correct))

    return sum(acc_list)/len(acc_list)


def eval_rocauc(y_true, y_pred):
    rocauc_list = []
    y_true = y_true.detach().cpu().numpy()
    if y_true.shape[1] == 1:
        # use the predicted class for single-class classification
        y_pred = F.softmax(y_pred, dim=-1)[:,1].unsqueeze(1).cpu().numpy()
    else:
        y_pred = y_pred.detach().cpu().numpy()

    for i in range(y_true.shape[1]):
        # AUC is only defined when there is at least one positive data.
        if np.sum(y_true[:, i] == 1) > 0 and np.sum(y_true[:, i] == 0) > 0:
            is_labeled = y_true[:, i] == y_true[:, i]
            score = roc_auc_score(y_true[is_labeled, i], y_pred[is_labeled, i])
                                
            rocauc_list.append(score)

    if len(rocauc_list) == 0:
        raise RuntimeError(
            'No positively labeled data available. Cannot compute ROC-AUC.')

    return sum(rocauc_list)/len(rocauc_list)


