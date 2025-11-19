import torch

from .FedModel import FedClient, FedServer


class MF_SM_Client(FedClient):
    def get_user_mixed_emb(self, user_emb, alpha, alpha_user_b_enable):
        user_b = self.user_b.to(user_emb.weight.device)
        label = self.label.to(user_emb.weight.device)
        weighted_emb = user_emb(user_b) * (label * 2 - 1).unsqueeze(1)
        if alpha_user_b_enable:
            return self.emb.weight.squeeze() + alpha * len(user_b) * weighted_emb.mean(dim=0)
        else:
            return self.emb.weight.squeeze() + alpha * weighted_emb.mean(dim=0)      

    def forward(self, user_emb, user_b):
        user_b = user_b.to(user_emb.device)
        scores = torch.sum(user_emb[self.idx] * user_emb[user_b], dim=-1).sigmoid()
        return scores

    def forward_all(self, user_emb):
        scores = torch.sum(user_emb[self.idx] * user_emb, dim=-1).sigmoid()
        return scores
    

class MF_SM_Server(FedServer):
    def collect_user_mixed_emb(self, alpha, alpha_user_b_enable):
        user_mixed_emb = torch.zeros_like(self.user_emb.weight)
        for client in self.clients:
            client_emb = client.get_user_mixed_emb(self.user_emb, alpha, alpha_user_b_enable)
            user_mixed_emb[client.idx] = client_emb
        user_mixed_emb.to(self.user_emb.weight.device)
        return user_mixed_emb