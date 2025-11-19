import torch
from torch import nn

from .FedModel import FedClient, FedServer


class NCF_SM_Client(FedClient):
    def get_user_mixed_emb(self, user_emb, alpha, alpha_user_b_enable):
        user_b = self.user_b.to(user_emb.weight.device)
        label = self.label.to(user_emb.weight.device)

        weighted_emb = user_emb(user_b) * (label * 2 - 1).unsqueeze(1)
        if alpha_user_b_enable:
            return self.emb.weight.squeeze() + alpha * alpha_user_b_enable * weighted_emb.mean(dim=0)
        else:
            return self.emb.weight.squeeze() + alpha * weighted_emb.mean(dim=0)            

    def forward(self, user_emb, user_b, mlp):
        self_embs = user_emb[self.idx].expand(len(user_b), -1)
        other_embs = user_emb[user_b]
        combined_emb = torch.cat([self_embs, other_embs], dim=1)
        scores = mlp(combined_emb).sigmoid().squeeze()
        return scores

    def forward_all(self, user_emb, mlp):
        self_embs = user_emb[self.idx].expand(self.user_cnt, -1)
        combined_emb = torch.cat([self_embs, user_emb], dim=1)
        scores = mlp(combined_emb).squeeze()
        return scores


class NCF_SM_Server(FedServer):
    def __init__(self, user_cnt, emb_dim):
        super().__init__(user_cnt, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * self.emb_dim, self.emb_dim),
            nn.ReLU(),
            nn.Linear(self.emb_dim, 1)
        )
        self.mlp.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)
    
    def collect_user_mixed_emb(self, alpha, alpha_user_b_enable):
        user_mixed_emb = torch.zeros_like(self.user_emb.weight)
        for client in self.clients:
            client_emb = client.get_user_mixed_emb(self.user_emb, alpha, alpha_user_b_enable)
            user_mixed_emb[client.idx] = client_emb
        user_mixed_emb.to(self.user_emb.weight.device)
        return user_mixed_emb