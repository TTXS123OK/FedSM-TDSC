import numpy as np
import torch
import random
import os


def evaluate_one_user(scores, pos_list, top_k):
    if not pos_list:
        return np.array([np.nan, np.nan, np.nan])

    dcg_weight = 1 / np.log2(np.arange(2, top_k + 2))
    idcg = dcg_weight[:min(top_k, len(pos_list))].sum()
    hit, dcg = 0, 0

    _, rating_k = torch.topk(scores, top_k)
    rating_k = rating_k.cpu().tolist()

    for i, v in enumerate(rating_k):
        if v in pos_list:
            hit += 1
            dcg += dcg_weight[i]

    precision = hit / top_k
    recall = hit / len(pos_list)
    ndcg = dcg / idcg

    return np.array([precision, recall, ndcg])


def evaluate(user_iter, top_k):
    result = []
    for scores, pos_list in user_iter:
        result.append(evaluate_one_user(scores, pos_list, top_k))
    result = np.nanmean(result, axis=0)
    return {'precision': result[0], 'recall': result[1], 'ndcg': result[2]}


def setup_random_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
