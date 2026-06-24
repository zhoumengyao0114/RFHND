import numpy as np
import torch
from torch.utils.data.dataset import Dataset
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, Amazon
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from dhg.data import CoauthorshipCora,CocitationCora,CoauthorshipDBLP,CocitationCiteseer,News20
import torch
import pickle
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from torch_geometric.data import Data
import torch
from typing import List, Tuple
from data_utils import add_hypergraph_self_loops
from dhg import Hypergraph
# from data_sy import load_sy_dataset
from torch_sparse import coalesce
from typing import List, Set  # 添加类型注解
from torch_scatter import scatter

def load_dataset(args,device):
    if args.dataset in ('CoauthorshipCora', 'CocitationCora','CoauthorshipDBLP','CocitationCiteseer','CocitationPubmed','News20','zoo','YelpRestaurant','HouseCommittees','WalmartTrips'):
        dataset_ind = load_graph_dataset( args.dataset,args,device)
    else:
        raise ValueError('Invalid dataname')
    return dataset_ind

#数据集划分
def rand_train_test_idx(label, train_prop=.5, valid_prop=.25, ignore_negative=True, balance=True):
    if not balance:
        if ignore_negative:
            labeled_nodes = torch.where(label != -1)[0]
        else:
            labeled_nodes = label

        n = labeled_nodes.shape[0]
        train_num = int(n * train_prop)
        valid_num = int(n * valid_prop)

        perm = torch.as_tensor(np.random.permutation(n))

        train_indices = perm[:train_num]
        val_indices = perm[train_num:train_num + valid_num]
        test_indices = perm[train_num + valid_num:]

        if not ignore_negative:
            return train_indices, val_indices, test_indices

        train_idx = labeled_nodes[train_indices]
        valid_idx = labeled_nodes[val_indices]
        test_idx = labeled_nodes[test_indices]

        split_idx = {'train': train_idx,
                     'valid': valid_idx,
                     'test': test_idx}
    else:
        indices = []
        for i in range(label.max()+1):
            index = torch.where((label == i))[0].view(-1)
            index = index[torch.randperm(index.size(0))]
            indices.append(index)

        percls_trn = int(train_prop/(label.max()+1)*len(label))
        val_lb = int(valid_prop*len(label))
        train_idx = torch.cat([i[:percls_trn] for i in indices], dim=0)
        rest_index = torch.cat([i[percls_trn:] for i in indices], dim=0)
        rest_index = rest_index[torch.randperm(rest_index.size(0))]
        valid_idx = rest_index[:val_lb]
        test_idx = rest_index[val_lb:]
        split_idx = {'train': train_idx,
                     'valid': valid_idx,
                     'test': test_idx}
    return split_idx


def hyperedges_to_forward_connections(
    hg_e: List[Tuple[int, ...]], 
    num_nodes: int
) -> torch.LongTensor:

    V = []  # 存储所有节点ID
    E = []  # 存储对应的超边ID
    he_id = 0  # 超边ID从0开始分配
    for nodes_in_he in hg_e:
        # 记录当前超边的所有节点和对应的超边ID
        V.extend(nodes_in_he)
        E.extend([he_id] * len(nodes_in_he))
        he_id += 1
        H = num_nodes - max(V)-1
    if max(V)+1<num_nodes:
        V.extend(torch.arange(max(V)+1,num_nodes))
        E.extend(torch.arange(max(E)+1,max(E)+1+H))
    
    # 转换为PyTorch张量 [V, E]
    edge_index = torch.LongTensor([V, E])
    return edge_index


def load_citation_dataset(path, dataset):
    '''
    this will read the citation dataset from HyperGCN, and convert it edge_list to 
    [[ -V- | -E- ]
     [ -E- | -V- ]]
    '''
    print(f'Loading hypergraph dataset from hyperGCN: {dataset}')

    # first load node features:
    with open(os.path.join(path, 'features.pickle'), 'rb') as f:
        features = pickle.load(f)
        features = features.todense()

    # then load node labels:
    with open(os.path.join(path, 'labels.pickle'), 'rb') as f:
        labels = pickle.load(f)

    num_nodes, feature_dim = features.shape
    assert num_nodes == len(labels)
    print(f'number of nodes:{num_nodes}, feature dimension: {feature_dim}')

    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)

    # The last, load hypergraph.
    with open(os.path.join(path, 'hypergraph.pickle'), 'rb') as f:
        hypergraph = pickle.load(f)

    print(f'number of hyperedges: {len(hypergraph)}')

    edge_idx = 0
    node_list = []
    edge_list = []
    for he in hypergraph.keys():
        cur_he = hypergraph[he]
        cur_size = len(cur_he)

        node_list += list(cur_he)
        edge_list += [edge_idx] * cur_size
        edge_idx += 1

    edge_index = np.array([ node_list ,
                            edge_list ], dtype = int)
    edge_index = torch.LongTensor(edge_index)

    data = Data(x = features,
                edge_index = edge_index,
                y = labels)
    total_num_node_id_he_id = edge_index.max() + 1
    data.edge_index, data.edge_attr = coalesce(data.edge_index, 
            None, 
            total_num_node_id_he_id, 
            total_num_node_id_he_id)

    data.num_features = features.shape[-1]
    data.num_classes = len(np.unique(labels.numpy()))
    data.num_nodes = num_nodes
    data.num_hyperedges = len(hypergraph)

    return data


def load_LE_dataset(path: str, dataset: str) -> tuple[Data, List[Set[int]]]:

    # 1. 加载节点特征和标签（与原代码相同）
    content_file = os.path.join(path, f'{dataset}.content')
    idx_features_labels = np.genfromtxt(content_file, dtype=np.dtype(str))
    features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
    labels = torch.LongTensor(idx_features_labels[:, -1].astype(float))

    # 2. 构建节点ID映射
    idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
    idx_map = {old_id: new_id for new_id, old_id in enumerate(idx)}

    # 3. 加载边数据并映射ID
    edges_file = os.path.join(path, f'{dataset}.edges')
    edges_unordered = np.genfromtxt(edges_file, dtype=np.int32)
    edges = np.array(
        list(map(idx_map.get, edges_unordered.flatten())),
        dtype=np.int32
    ).reshape(edges_unordered.shape)

    # 4. 转换为二分图格式 [节点ID, 超边ID]
    edge_index = edges.T
    num_nodes = edge_index[0].max() + 1
    num_he = edge_index[1].max() + 1

    # 5. 提取超边集合（关键修改点）
    edge_list = _extract_hyperedge_sets(edge_index, num_nodes)

    # 6. 构建Data对象（与原代码相同）
    # edge_index = np.hstack((edge_index, edge_index[::-1, :]))
    data = Data(
        x=torch.FloatTensor(features[:num_nodes].todense()),
        edge_index=torch.LongTensor(edge_index),
        y=labels[:num_nodes]
    )
    data.edge_index, _ = coalesce(data.edge_index, None, *data.edge_index.max(dim=1)[0] + 1)
    data.num_nodes = num_nodes
    data.num_hyperedges = num_he
    data.num_features = data.x.shape[-1]
    data.num_classes = len(torch.unique(labels[:num_nodes]))

    return data, edge_list

def load_cornell_dataset(path, dataset, feature_noise =1, feature_dim = None):
    
    print(f'Loading hypergraph dataset from cornell: {dataset}')

    # first load node labels
    df_labels = pd.read_csv(os.path.join(path, f'node-labels-{dataset}.txt'), names = ['node_label'])
    num_nodes = df_labels.shape[0]
    labels = df_labels.values.flatten()
    print(labels)
    # then create node features.
    num_classes = df_labels.values.max()
    features = np.zeros((num_nodes, num_classes))

    features[np.arange(num_nodes), labels - 1] = 1
    if feature_dim is not None:
        num_row, num_col = features.shape
        zero_col = np.zeros((num_row, feature_dim - num_col), dtype = features.dtype)
        features = np.hstack((features, zero_col))

    features = np.random.normal(features, feature_noise, features.shape)
    print(f'number of nodes:{num_nodes}, feature dimension: {features.shape[1]}')

    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)
    labels = labels - labels.min() # shift label to 0

    p2hyperedge_list = os.path.join(path, f'hyperedges-{dataset}.txt')
    node_list = []
    he_list = []
    he_id = 0

    with open(p2hyperedge_list, 'r') as f:
        for line in f:
            if line[-1] == '\n':
                line = line[:-1]
            cur_set = line.split(',')
            cur_set = [int(x) for x in cur_set]

            node_list += cur_set
            he_list += [he_id] * len(cur_set)
            he_id += 1
    # shift node_idx to start with 0.
    node_idx_min = np.min(node_list)
    node_list = [x - node_idx_min for x in node_list]

    edge_index = [node_list , 
                  he_list ]

    edge_index = torch.LongTensor(edge_index)

    data = Data(x = features,
                edge_index = edge_index,
                y = labels)
    assert data.y.min().item() == 0
    
    total_num_node_id_he_id = edge_index.max() + 1
    data.edge_index, data.edge_attr = coalesce(data.edge_index, 
            None, 
            total_num_node_id_he_id, 
            total_num_node_id_he_id)

    data.num_features = features.shape[-1]
    data.num_classes = len(np.unique(labels.numpy()))
    data.num_nodes = num_nodes
    data.num_hyperedges = he_id - num_nodes
    
    return data

def _extract_hyperedge_sets(edge_index: np.ndarray, num_nodes: int) -> List[Set[int]]:
    nodes, hyperedges = edge_index[0], edge_index[1]
    assert hyperedges.min() >= num_nodes, "超边ID必须 ≥ 节点数"

    # 使用字典暂存超边节点
    hyperedge_dict = {}
    for node, he in zip(nodes, hyperedges):
        hyperedge_dict.setdefault(he, set()).add(node) 

    # 转换为排序后的集合列表
    return [hyperedge_dict[he] for he in sorted(hyperedge_dict)]

def precompute_edge_pairs(edge_index):
        node_ids, edge_ids = edge_index

    # 按 hyperedge 排序
        sorted_edge_ids, perm = torch.sort(edge_ids)
        sorted_node_ids = node_ids[perm]

        counts = scatter(torch.ones_like(sorted_edge_ids), sorted_edge_ids, dim=0, reduce='sum')

        #没有自环
        # row_idx = []
        # col_idx = []
        # start = 0
        # for c in counts.tolist():
        #     if c <= 1:
        #         start += c
        #         continue
        #     idx = torch.arange(c)
        #     i_idx_list = []
        #     j_idx_list = []
        #     for i in range(c-1):
        #         j_range = torch.arange(i+1, c)
        #         i_idx_list.append(torch.full_like(j_range, i))
        #         j_idx_list.append(j_range)
        #     i_idx = torch.cat(i_idx_list)
        #     j_idx = torch.cat(j_idx_list)
        #     row_idx.append(i_idx + start)
        #     col_idx.append(j_idx + start)
        #     row_idx.append(j_idx + start)   # 反向
        #     col_idx.append(i_idx + start)
        #     start += c
        #有自环
        row_idx = []
        col_idx = []
        start = 0
        for c in counts.tolist():
            if c <= 0:
                start += c
                continue
            idx = torch.arange(c)

        # ---- 添加自环 (i,i) ----
            row_idx.append(idx + start)
            col_idx.append(idx + start)

            if c > 1:
                i_idx_list = []
                j_idx_list = []
                for i in range(c-1):
                    j_range = torch.arange(i+1, c)
                    i_idx_list.append(torch.full_like(j_range, i))
                    j_idx_list.append(j_range)
                i_idx = torch.cat(i_idx_list)
                j_idx = torch.cat(j_idx_list)
                row_idx.append(i_idx + start)
                col_idx.append(j_idx + start)
                row_idx.append(j_idx + start)   # 反向
                col_idx.append(i_idx + start)
            start += c

        if len(row_idx) == 0:
            return None, None
        row_idx = torch.cat(row_idx)
        col_idx = torch.cat(col_idx)
        node_i = sorted_node_ids[row_idx]
        node_j = sorted_node_ids[col_idx]
        edge_pair = sorted_edge_ids[row_idx]
        return node_i ,node_j,edge_pair


def load_graph_dataset(dataname,args,device):
    """CoauthorshipCora,CocitationCora,CoauthorshipDBLP,CocitationCiteseer """
    # dataset = eval(dataname)() 
    # # feature = add_noise_to_features(dataset['features'], noise_type='gaussian', noise_rate=0.2, seed=0)
    # # edge_list = add_noise_to_edge_list_by_edges(dataset['edge_list'], num_nodes=2708, noise_factor=0.2, seed=0)
    # edge_index = hyperedges_to_forward_connections(dataset['edge_list'],dataset["num_vertices"])
    # # edge_index =add_hypergraph_self_loops(edge_index,dataset["num_vertices"])
    # node_i ,node_j,edge_pair = precompute_edge_pairs(edge_index)
    # data_dict = {
    # 'num_classes':dataset['num_classes'],
    # 'num_vertices':dataset['num_vertices'],
    # 'dim_features':dataset['dim_features'],
    # 'edge_list':dataset['edge_list'],
    # 'edge_index':edge_index,
    # "features":dataset['features'], 
    # "labels": dataset['labels'], 
    # "node_i": node_i,
    # "node_j": node_j,
    # "edge_pair": edge_pair,
    # }
    # data_dict = {
    # 'num_classes':dataset['num_classes'],
    # 'num_vertices':dataset['num_vertices'],
    # 'dim_features':dataset['dim_features'],
    # 'edge_list':dataset['edge_list'],
    # 'edge_index':edge_index,
    # "features":feature, 
    # "labels": dataset['labels'], 
    # "node_i": node_i,
    # "node_j": node_j,
    # "edge_pair": edge_pair,
    # }
    """Pubmed,Zoo, NTU2012 ,ModelNet40,WALMART, Senate, House """
    # dataset = load_citation_dataset('./data/cocitation/pubmed', 'CocitationPubmed')
    # dataset,edge =load_LE_dataset('./data/zoo', 'zoo')
    # # dataset,edge =load_LE_dataset('./data/ModelNet40', 'ModelNet40')
    dataset,edge =load_LE_dataset('./data/NTU2012', 'NTU2012')
    # # dataset,edge = load_LE_dataset('./data/Mushroom', 'Mushroom')
    # # edge_index = hyperedges_to_forward_connections(edge,int(dataset.num_nodes))
    # # dataset =load_cornell_dataset('./data/house-committees', 'house-committees', feature_noise =1, feature_dim = 100)
    # # dataset =load_cornell_dataset('./data/senate-committees', 'senate-committees', feature_noise = 1, feature_dim =100)
    # dataset =load_cornell_dataset('./data/walmart-trips', 'walmart-trips', feature_noise = 1, feature_dim =100)
    # dataset =load_cornell_dataset('./data/synthetic-0.5', 'synthetic-0.5', feature_noise =1, feature_dim =256)
    edge_index =dataset.edge_index
    node_i ,node_j,edge_pair = precompute_edge_pairs(edge_index)
    data_dict = {
    'num_classes':dataset.num_classes,
    'num_vertices':int(dataset.num_nodes),
    'dim_features':dataset.num_features,
    'edge_index':edge_index,
    "features":dataset.x, 
    "labels": dataset.y, 
    "node_i": node_i,
    "node_j": node_j,
    "edge_pair": edge_pair,
    }
    return data_dict 