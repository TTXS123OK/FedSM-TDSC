import torch

from .FedModel import FedClient, FedServer


class MF_Client(FedClient):

    def forward(self, user_emb, user_b):
        scores = torch.sum(self.emb.weight[0] * user_emb[user_b], dim=-1).sigmoid()
        return scores

    def forward_all(self, user_emb):
        scores = torch.sum(self.emb.weight[0] * user_emb, dim=-1)
        return scores
    

MF_Server = FedServer