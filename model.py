import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor, matmul
from torch_geometric.utils import degree
from torch_scatter import scatter
from HNN import *
import numpy as np
from dhg import Hypergraph
from data_utils import add_hypergraph_self_loops
from data_utils import MLP
import torch
from torch_scatter import scatter

class RFHND(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.edge_index = None
        self.damping = args.damping
        self.edgenet = args.edgenet
        if self.edgenet:
            self.mlp_1 = MLP( 2*args.num_hid, args.num_hid, args.num_hid, 2, args.dropout)
            if args.channel_curv: 
                self.mlp_2 = MLP( args.num_hid, args.num_hid, args.num_hid, 2, args.dropout)
            else:
                print("use_channel_curv is False")
                self.mlp_2 = MLP( args.num_hid, args.num_hid, 1, 2, args.dropout)
        else:
            self.a = nn.Parameter(torch.tensor(0.5))

    def set_edges(self, edge_index,node_i ,node_j,edge_pair):
        self.edge_index = edge_index
        self.node_i= node_i
        self.node_j = node_j
        self.edge_pair = edge_pair

    def forward(self, t, H):
        """
        Hypergraph incidence format expected for self.edge_index:
        - self.edge_index[0]: node indices (v)
        - self.edge_index[1]: hyperedge indices (e)
        Message passing: v -> e (aggregate) then e -> v (distribute),
        with curvature computed per hyperedge and applied on e->v messages.
        """
        if self.damping:
            norm = torch.norm(H, p=2, dim=1, keepdim=True) + 1e-8
            H = H / norm

        if self.edgenet:
            curv_e = self.curvature_edges(H, self.edge_index)
        else:
            curv_e = torch.clamp(self.a, 1e-8, 1)
        deg = torch.bincount(self.edge_index[0])
        # e -> v message with optional damping
        if self.damping:
            H_msg = self.hyperedge_curvature_weighted_sum( H, self.edge_index,self.node_i,self.node_j,self.edge_pair,curv_e, deg)  
        else:
            H_msg = self.hyperedge_curvature_weighted_sum_t( H, self.edge_index,self.node_i,self.node_j,self.edge_pair,curv_e, deg) 

        # Aggregate messages back to nodes
        H_out = scatter(H_msg[self.edge_index[1]], self.edge_index[0], dim=0, reduce="mean")

        # if self.damping:
        #     norm = torch.norm(H_out, p=2, dim=1, keepdim=True) + 1e-8
        #     H_out = H_out / norm
        # H_out = H_out
        return H_out


    def curvature_edges(self, H, edge_index):
        node_ids = edge_index[0]  
        edge_ids = edge_index[1]  
    # Step 1: hyperedge-level aggregated embeddings (node->edge)
        H_e = scatter(H[node_ids], edge_ids, dim=0, reduce="mean")  
    # Step 2: incidence-level input (concat edge->node twice for symmetry)
        edge_node_features = torch.cat([(H[node_ids]), (H_e[edge_ids])], dim=1)
        inc_in = scatter(edge_node_features, edge_ids , dim=0, reduce='mean')
        # inc_in = torch.cat((H_e, H_e), dim=1)  
    # Step 3: MLP_1 on incidence features, aggregate to node-level
        hid_inc = F.gelu(self.mlp_1(inc_in))                      
        hid_node = scatter(hid_inc[edge_ids], node_ids, dim=0, reduce="mean") 
    # Step 4: node->edge aggregation
        hid_edge= scatter(hid_node[node_ids], edge_ids, dim=0, reduce="mean")  
    # Step 5: MLP_2 to get curvature scores per-incidence
        curv = self.mlp_2(hid_edge)  
        return  curv 


    def hyperedge_curvature_weighted_sum(self, H, edge_index,node_i,node_j,edge_pair, curv, deg):
        H_i = H[node_i]
        H_j = H[node_j]
        cos = (H_i * H_j).sum(dim=1, keepdim=True) / (H_i.norm(dim=1, keepdim=True) * H_j.norm(dim=1, keepdim=True) + 1e-9)
        delta = H_j -cos * H_i
        # delta = H_j -   H_i

    # 权重
        deg_i = deg[node_i].float()
        deg_j = deg[node_j].float()
        w = (deg_i * deg_j).pow(-0.5).unsqueeze(1)
        delta_weighted = delta * w
    # scatter 加权求和
        H_edge = scatter(delta_weighted, edge_pair, dim=0, reduce='mean')  # 直接加权求和
    # 乘曲率
        H_edge = curv * H_edge

        return H_edge

   
    

    def hyperedge_curvature_weighted_sum_t(self, H, edge_index,node_i,node_j,edge_pair, curv, deg):
        H_i = H[node_i]
        H_j = H[node_j]
        cos = (H_i * H_j).sum(dim=1, keepdim=True) / (H_i.norm(dim=1, keepdim=True) * H_j.norm(dim=1, keepdim=True) + 1e-9)
        delta = H_j - H_i

    # 权重
        deg_i = deg[node_i].float()
        deg_j = deg[node_j].float()
        # w = torch.sqrt(deg_i * deg_j).unsqueeze(1)
        w = (deg_i * deg_j).pow(-0.5).unsqueeze(1)
        delta_weighted = delta * w
    # scatter 加权求和
        H_edge = scatter(delta_weighted, edge_pair, dim=0, reduce='mean')  # 直接加权求和
    # 乘曲率
        H_edge = curv * H_edge

        return H_edge
        

    


