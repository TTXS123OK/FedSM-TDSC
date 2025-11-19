import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from .FedModel import FedClient, FedServer

class GCN_SM_Client(FedClient):
    def __init__(self, user_cnt, emb_dim, idx, train_pos, val_pos, test_pos, neg_ratio):
        super().__init__(user_cnt, emb_dim, idx, train_pos, val_pos, test_pos, neg_ratio)
        # Build local adjacency matrix
        edges = []
        for pos in train_pos:
            edges.append([self.idx, pos])
            edges.append([pos, self.idx])
        if len(edges) > 0:
            self.edge_index = torch.LongTensor(edges).t().contiguous()
        else:
            self.edge_index = torch.LongTensor(2, 0)
        
        # Initialize a GCN layer
        self.gcn_conv = GCNConv(emb_dim, emb_dim)

    def get_user_mixed_emb(self, user_emb, alpha, alpha_user_b_enable):
        device = user_emb.weight.device
        user_b = self.user_b.to(device)
        label = self.label.to(device)
        
        # Get embedded after graph convolution
        weighted_emb = user_emb(user_b) * (label * 2 - 1).unsqueeze(1)
        
        if alpha_user_b_enable:
            return self.emb.weight.squeeze() + alpha * len(user_b) * weighted_emb.mean(dim=0)
        else:
            return self.emb.weight.squeeze() + alpha * weighted_emb.mean(dim=0)

    def forward(self, user_emb, user_b):
        # Ensure user_emb and edge_index are on the same device
        device = user_emb.device
        self.edge_index = self.edge_index.to(device)

        # Apply GCN layer
        x = self.gcn_conv(user_emb, self.edge_index)
        
        user_b = user_b.to(device)
        scores = torch.sum(x[self.idx] * x[user_b], dim=-1).sigmoid()
        return scores

    def forward_all(self, user_emb):
        # Ensure user_emb and edge_index are on the same device
        device = user_emb.device
        self.edge_index = self.edge_index.to(device)

        # Apply GCN layer
        x = self.gcn_conv(user_emb, self.edge_index)
        scores = torch.sum(x[self.idx] * x, dim=-1).sigmoid()
        return scores

class GCN_SM_Server(FedServer):
    def __init__(self, user_cnt, emb_dim, n_layers=3):
        super().__init__(user_cnt, emb_dim)
        self.n_layers = n_layers
        
    def aggregate_embeddings(self, edge_index_list, mixed_embeddings):
        """Aggregate embeddings from all clients"""
        device = mixed_embeddings.device
        
        # Merge all edges and move to correct device
        all_edges = torch.cat([edge.to(device) for edge in edge_index_list], dim=1)
        
        # Initialize embeddings
        all_emb = mixed_embeddings.clone()
        embs = [all_emb]
        
        # Calculate normalization coefficients
        row, col = all_edges
        deg = torch.bincount(row, minlength=self.user_cnt).to(device)
        deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # Multi-layer propagation
        for layer in range(self.n_layers):
            # Message passing
            temp_emb = torch.zeros_like(all_emb)
            temp_emb.index_add_(0, row, norm.unsqueeze(1) * all_emb[col])
            all_emb = temp_emb
            embs.append(all_emb)
        
        # Aggregate between layers
        light_out = torch.stack(embs, dim=0).mean(dim=0)
        return light_out

    def collect_user_mixed_emb(self, alpha, alpha_user_b_enable):
        device = self.user_emb.weight.device
        
        # First collect mixed embeddings from each client
        user_mixed_emb = torch.zeros_like(self.user_emb.weight)
        for client in self.clients:
            client_emb = client.get_user_mixed_emb(self.user_emb, alpha, alpha_user_b_enable)
            user_mixed_emb[client.idx] = client_emb
            
        # Collect all edges from clients
        edge_index_list = [client.edge_index for client in self.clients]
        
        # Perform graph convolution aggregation
        return self.aggregate_embeddings(edge_index_list, user_mixed_emb) 