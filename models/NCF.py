import torch
from torch import nn

from .FedModel import FedClient, FedServer


class NCF_Client(FedClient):
    def forward(self, user_emb, user_b, mlp):
        self_embs = self.emb.weight[0].expand(len(user_b), -1)
        other_embs = user_emb[user_b]
        combined_emb = torch.cat([self_embs, other_embs], dim=1)
        scores = mlp(combined_emb).sigmoid().squeeze()
        return scores

    def forward_all(self, user_emb, mlp):
        self_embs = self.emb.weight[0].expand(self.user_cnt, -1)
        all_user_embs = user_emb
        combined_emb = torch.cat([self_embs, all_user_embs], dim=1)
        scores = mlp(combined_emb).squeeze()
        return scores


class NCF_Server(FedServer):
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