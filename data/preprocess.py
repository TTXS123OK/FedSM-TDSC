import argparse
import pandas as pd
import random
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="preprocess data")
    parser.add_argument("--dataset", type=str, default="yelp", choices=["yelp", "flixster", "ciao", "epinions"])
    parser.add_argument("--dense", type=int, default=1)
    args = parser.parse_args()
    return args


def load_dataset(name):
    interaction_set = set()

    if name == 'yelp':
        with open("yelp/yelp_friendship.txt", 'r') as file:
            for line in tqdm(file.readlines()):
                parts = line.strip().split(',')
                a = int(parts[0])
                if len(parts) > 1:
                    for b in map(int, parts[1].split()):
                        if a < b:
                            interaction_set.add((a, b))
                        if b < a:
                            interaction_set.add((b, a))

    if name == 'flixster':
        df = pd.read_csv("flixster/edges.csv", header=None, names=["user_id", "friend_id"])
        for index, row in tqdm(df.iterrows()):
            a, b = int(row["user_id"]), int(row["friend_id"])
            if a < b:
                interaction_set.add((a, b))
            if b < a:
                interaction_set.add((b, a))

    if name == 'ciao':
        df = pd.read_csv("ciao/trustnetwork.txt", header=None, names=["user_id", "friend_id"],
                         sep="::::", engine='python')
        for index, row in tqdm(df.iterrows()):
            a, b = int(row["user_id"]), int(row["friend_id"])
            if a < b:
                interaction_set.add((a, b))
            if b < a:
                interaction_set.add((b, a))

    if name =="epinions":
        df = pd.read_csv("epinions/soc-Epinions1.txt", sep='\t', header=None, names=["user_id", "friend_id"])
        for index, row in tqdm(df.iterrows()):
            a, b = int(row["user_id"]), int(row["friend_id"])
            if a < b:
                interaction_set.add((a, b))
            if b < a:
                interaction_set.add((b, a))
                
    dataset = {}
    for a, b in interaction_set:
        if a not in dataset:
            dataset[a] = {b}
        else:
            dataset[a].add(b)
        if b not in dataset:
            dataset[b] = {a}
        else:
            dataset[b].add(a)
    return dataset


def dump_data(data, cnt, filename):
    dataset = {}
    for a, b in data:
        if a not in dataset:
            dataset[a] = [b]
        else:
            dataset[a].append(b)
        if b not in dataset:
            dataset[b] = [a]
        else:
            dataset[b].append(a)

    with open(filename, 'w') as f:
        for i in range(cnt):
            line = [i]
            if i in dataset:
                line += dataset[i]
            f.write(' '.join(map(str, line)) + '\n')


if __name__ == '__main__':
    args = parse_args()
    dataset = load_dataset(args.dataset)

    while True:
        edges = sum([len(dataset[i]) for i in dataset]) // 2
        print(f'users: {len(dataset)}, edges: {edges}')
        filtered = [i for i in dataset if len(dataset[i]) < args.dense]
        for i in filtered:
            for j in dataset.pop(i):
                dataset[j].remove(i)
        if not filtered:
            break

    id_mapping = {}
    data = []
    cnt = 0
    for i in dataset:
        if i not in id_mapping:
            id_mapping[i] = cnt
            cnt += 1
        for j in dataset[i]:
            if j not in id_mapping:
                id_mapping[j] = cnt
                cnt += 1
            if id_mapping[i] < id_mapping[j]:
                data.append((id_mapping[i], id_mapping[j]))

    random.shuffle(data)
    train_split = int(len(data) * 0.7)
    val_split = int(len(data) * 0.9)
    
    train_data = data[:train_split]
    val_data = data[train_split:val_split]
    test_data = data[val_split:]
    
    dump_data(train_data, cnt, f'{args.dataset}/train.txt')
    dump_data(val_data, cnt, f'{args.dataset}/val.txt')
    dump_data(test_data, cnt, f'{args.dataset}/test.txt')
