import torch
import torch.nn as nn
import numpy as np


class FedClient(nn.Module):
    def __init__(self, user_cnt, emb_dim, idx, train_pos, val_pos, test_pos, neg_ratio):
        super(FedClient, self).__init__()
        self.user_cnt = user_cnt
        self.emb_dim = emb_dim
        self.idx = idx
        self.train_pos = train_pos
        self.val_pos = val_pos
        self.test_pos = test_pos
        self.neg_ratio = neg_ratio
        self.masks = [idx] + train_pos
        self.masks_test = [idx] + train_pos + val_pos

        user_b = [b for b in train_pos]
        label = [1 for b in train_pos]
        for _ in train_pos:
            for __ in range(neg_ratio):
                while True:
                    b = np.random.randint(0, user_cnt)
                    if b not in self.masks:
                        break
                user_b.append(b)
                label.append(0)
        self.user_b = torch.Tensor(user_b).long()
        self.label = torch.Tensor(label).float()

        self.emb = nn.Embedding(1, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def compute_js_divergence(self, shared_emb):
        # Get original embedding and reshape if needed
        orig_emb = self.emb.weight.squeeze()
        
        # Apply softmax to both embeddings at once
        P = torch.nn.functional.softmax(orig_emb, dim=-1)
        Q = torch.nn.functional.softmax(shared_emb, dim=-1)
        
        # Calculate M = (P + Q)/2 
        M = 0.5 * (P + Q)
        
        # Compute KL divergences using vectorized operations
        # KL(P||M) = sum(P * log(P/M))
        # KL(Q||M) = sum(Q * log(Q/M))
        eps = 1e-10  # Small constant to prevent log(0)
        js_div = 0.5 * (
            torch.sum(P * torch.log(P / (M + eps) + eps)) +
            torch.sum(Q * torch.log(Q / (M + eps) + eps))
        )
        
        return js_div

    def compute_distance(self, shared_emb):
        # Get current client's embedding
        client_emb = self.emb.weight.squeeze()

        # Calculate Euclidean distance between client's embedding and its corresponding shared embedding
        # Formula: sqrt(sum((x1-x2)^2))
        self_distance = torch.sqrt(
            torch.sum((client_emb - shared_emb[self.idx]) ** 2))

        # Calculate average Euclidean distance between client's embedding and all shared embeddings
        all_distances = torch.sqrt(
            torch.sum((client_emb.unsqueeze(0) - shared_emb) ** 2, dim=1))
        avg_distance = torch.mean(all_distances)

        return self_distance, avg_distance


class FedServer(nn.Module):
    def __init__(self, user_cnt, emb_dim):
        super(FedServer, self).__init__()
        self.user_cnt = user_cnt
        self.emb_dim = emb_dim
        self.clients = []
        self.train_size = 0
        self.user_emb = nn.Embedding(user_cnt, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)

    def add_client(self, client):
        self.clients.append(client)
        self.train_size += len(client.user_b)
