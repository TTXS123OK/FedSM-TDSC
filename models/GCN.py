import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from .FedModel import FedClient, FedServer

class GCN_Client(FedClient):
    def __init__(self, user_cnt, emb_dim, idx, train_pos, val_pos, test_pos, neg_ratio):
        super().__init__(user_cnt, emb_dim, idx, train_pos, val_pos, test_pos, neg_ratio)
        # Build local adjacency matrix
        self.edge_index = self._build_edge_index(train_pos)
        self.gcn_conv = GCNConv(emb_dim, emb_dim)  # Initialize a GCN layer

    def _build_edge_index(self, train_pos):
        # Build user-user interaction edges
        edges = []
        for pos in train_pos:
            edges.append([self.idx, pos])
            edges.append([pos, self.idx])
        if len(edges) > 0:
            return torch.LongTensor(edges).t().contiguous()
        return torch.LongTensor(2, 0)

    def forward(self, user_emb, user_b):
        # Apply GCN layer
        x = self.gcn_conv(user_emb, self.edge_index)
        # Calculate scores using graph convolutional embeddings
        scores = torch.sum(x[self.idx] * x[user_b], dim=-1).sigmoid()
        return scores

    def forward_all(self, user_emb):
        # Ensure user_emb and edge_index are on the same device
        device = user_emb.device
        self.edge_index = self.edge_index.to(device)

        # Apply GCN layer
        x = self.gcn_conv(user_emb, self.edge_index)
        scores = torch.sum(x[self.idx] * x, dim=-1)
        return scores

class GCN_Server(FedServer):
    def __init__(self, user_cnt, emb_dim, n_layers=3):
        super().__init__(user_cnt, emb_dim)
        self.n_layers = n_layers
        
    def aggregate_embeddings(self, edge_index_list, client_embeddings):
        """Aggregate embeddings from all clients"""
        # Merge all edges
        all_edges = torch.cat(edge_index_list, dim=1)
        
        # Initialize embeddings
        all_emb = self.user_emb.weight.clone()
        embs = [all_emb]
        
        # Calculate normalization coefficients
        row, col = all_edges
        deg = torch.bincount(row, minlength=self.user_cnt)
        deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # Multi-layer propagation
        for layer in range(self.n_layers):
            # Message passing
            temp_emb = torch.zeros_like(all_emb)
            temp_emb.index_add_(0, row, norm.unsqueeze(1) * all_emb[col])
            all_emb = temp_emb
            embs.append(all_emb)
        
        # Aggregate across layers
        light_out = torch.stack(embs, dim=0).mean(dim=0)
        return light_out