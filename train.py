import argparse
import json
import torch
import torch.nn as nn
import numpy as np
from dataset import Dataset
from datetime import datetime
from tqdm import tqdm
import time

from evaluate import setup_random_seed, evaluate as _evaluate
from models.MF import MF_Client, MF_Server
from models.MF_SM import MF_SM_Client, MF_SM_Server
from models.NCF import NCF_Client, NCF_Server
from models.NCF_SM import NCF_SM_Client, NCF_SM_Server
from models.GCN import GCN_Client, GCN_Server
from models.GCN_SM import GCN_SM_Client, GCN_SM_Server


def parse_args():
    parser = argparse.ArgumentParser(description="training")
    parser.add_argument("--model", type=str, default="mf", choices=["mf", "mfsm", "ncf", "ncfsm", "gcn", "gcnsm"])
    parser.add_argument("--dataset", type=str, default="flixster", choices=["yelp", "epinions", "ciao", "flixster"])
    parser.add_argument("--emb_dim", type=int, default=64, help="dim of embedding layer")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--top_k", type=str, default="5,10,20", help="top k for evaluation metrics (comma-separated list or single integer)")
    parser.add_argument("--seed", type=int, default=2024, help="random seed")
    parser.add_argument("--epochs", type=int, default=200, help="number of epochs")
    parser.add_argument("--neg_ratio", type=int, default=3, help="negative sampling ratio")
    parser.add_argument("--batch_clients", type=int, default=64, help="number of clients per batch")
    parser.add_argument('--device', type=str, default="cuda:0", help="running device of the models")
    parser.add_argument('--alpha', type=float, default=10, help="the value of alpha")
    parser.add_argument('--alpha_user_b_enable', type=int, default=0, help="Deciding whether the value of alpha depends on the length of user_b")
    parser.add_argument('--log_time', action='store_true', help="Enable tqdm progress bar and print time info")
    parser.add_argument("--lr_decay", type=float, default=0.9, help="learning rate decay factor")
    parser.add_argument("--lr_decay_epochs", type=int, default=5, help="decay learning rate every n epochs")
    parser.add_argument("--n_layers", type=int, default=3,help="number of layers in GCN")
    args = parser.parse_args()
    
    # Convert top_k from string to list of integers
    args.top_k = [int(k) for k in args.top_k.split(',')]
    return args


def maybe_tqdm(iterator, enable, *args, **kwargs):
    if enable:
        return tqdm(iterator, *args, **kwargs)
    return iterator


def evaluate(server, top_k_list, sm_mode, alpha, mode='val'):
    def get_evaluate_iter():
        for client in server.clients:
            client.eval()
            scores = client.forward_all(users_emb, server.mlp) \
                if "NCF" in type(server).__name__ \
                else client.forward_all(users_emb)

            if (mode == 'val'):
                scores[client.masks] = - (1 << 10)
                pos_data = client.val_pos
            else:
                scores[client.masks_test] = - (1 << 10)
                pos_data = client.test_pos

            yield scores, pos_data

    server.eval()
    with torch.no_grad():
        if (sm_mode):
            users_emb = server.collect_user_mixed_emb(alpha, args.alpha_user_b_enable)
        else:
            users_emb = server.user_emb.weight

        # Batch compute JS divergence
        client_embs = torch.stack([client.emb.weight.squeeze() for client in server.clients])
        P = torch.nn.functional.softmax(client_embs, dim=-1)  # [num_clients, emb_dim]
        Q = torch.nn.functional.softmax(users_emb, dim=-1)    # [num_clients, emb_dim]
        
        # Calculate JS divergence for each client with their own public embedding
        M_self = 0.5 * (P + Q)  # [num_clients, emb_dim]
        eps = 1e-10
        
        # Calculate self JS divergence (diagonal elements)
        js_self_divs = 0.5 * (
            torch.sum(P * torch.log(P / (M_self + eps) + eps), dim=-1) +
            torch.sum(Q * torch.log(Q / (M_self + eps) + eps), dim=-1)
        )
        avg_self_js = js_self_divs.mean().item()

        # Calculate other JS divergence (off-diagonal elements)
        js_other_divs = []
        for i in range(len(server.clients)):
            # Calculate JS divergence with other clients' public embeddings
            other_indices = [j for j in range(len(server.clients)) if j != i]
            P_i = P[i].unsqueeze(0).expand(len(other_indices), -1)  # [num_others, emb_dim]
            Q_others = Q[other_indices]  # [num_others, emb_dim]
            M_others = 0.5 * (P_i + Q_others)
            
            js_others = 0.5 * (
                torch.sum(P_i * torch.log(P_i / (M_others + eps) + eps), dim=-1) +
                torch.sum(Q_others * torch.log(Q_others / (M_others + eps) + eps), dim=-1)
            )
            js_other_divs.append(js_others.mean())
        
        avg_other_js = torch.stack(js_other_divs).mean().item()

        all_metrics = {}
        for k in top_k_list:
            metrics = _evaluate(get_evaluate_iter(), k)
            for metric_name, value in metrics.items():
                all_metrics[f"{metric_name}@{k}"] = value
                
        # Add JS divergence metrics
        all_metrics['js_self'] = avg_self_js
        all_metrics['js_other'] = avg_other_js

        return all_metrics


if __name__ == "__main__":
    args = parse_args()
    print(','.join([f'{attr}={val}' for attr, val in args.__dict__.items()]))
    setup_random_seed(args.seed)
    dataset = Dataset(args.dataset)
    device = args.device
    ServerClass, ClientClass = None, None
    if (args.model == 'mf'):
        ServerClass, ClientClass = MF_Server, MF_Client
    elif (args.model == 'mfsm'):
        ServerClass, ClientClass = MF_SM_Server, MF_SM_Client
    elif (args.model == 'ncf'):
        ServerClass, ClientClass = NCF_Server, NCF_Client
    elif (args.model == 'ncfsm'):
        ServerClass, ClientClass = NCF_SM_Server, NCF_SM_Client
    elif (args.model == 'gcn'):
        ServerClass, ClientClass = GCN_Server, GCN_Client
    elif (args.model == 'gcnsm'):
        ServerClass, ClientClass = GCN_SM_Server, GCN_SM_Client

    if args.model == 'gcn' or args.model == 'gcnsm':
        server = ServerClass(dataset.user_cnt, args.emb_dim, args.n_layers).to(device)
    else:
        server = ServerClass(dataset.user_cnt, args.emb_dim).to(device)
    server.optimizer = torch.optim.Adam(server.parameters(), lr=args.lr)
    server_scheduler = torch.optim.lr_scheduler.StepLR(server.optimizer, 
                                                     step_size=args.lr_decay_epochs, 
                                                     gamma=args.lr_decay)

    # Create clients
    for i in range(dataset.user_cnt):
        client = ClientClass(dataset.user_cnt, args.emb_dim, i,
                             dataset.train[i], dataset.val[i], dataset.test[i],
                             args.neg_ratio).to(device)
        client.optimizer = torch.optim.Adam(client.parameters(), lr=args.lr)
        client.scheduler = torch.optim.lr_scheduler.StepLR(client.optimizer, 
                                                         step_size=args.lr_decay_epochs, 
                                                         gamma=args.lr_decay)
        server.add_client(client)
    criterion = nn.BCELoss(reduction='sum')

    # Initialize timing and evaluation
    start_time = time.time()
    sm_mode = "sm" in args.model
    initial_metrics = evaluate(server, args.top_k, sm_mode, args.alpha)
    results = [initial_metrics]
    
    # Store initial JS divergence values
    initial_js_self = initial_metrics['js_self']
    initial_js_other = initial_metrics['js_other']
    
    print(f"After initialization: {', '.join([f'{k}={v:.6f}' for k,v in results[-1].items()])}")
    prepare_time = time.time() - start_time
    print(f"First evaluation time: {prepare_time:.2f} seconds")

    performance_track = []  # Track the sum of metrics

    # Initialize best model tracking
    best_val_performance = 0
    best_epoch = 0
    best_state_dict = None

    for epoch in maybe_tqdm(range(1, args.epochs + 1), args.log_time, desc='Epochs'):
        epoch_start_time = time.time()
        server.train()
        epoch_loss = 0.
        clients_idx = np.arange(dataset.user_cnt)
        np.random.shuffle(clients_idx)
        num_batches = (dataset.user_cnt + args.batch_clients - 1) // args.batch_clients

        stage_times = {'collect_mixed_emb': 0, 'prediction': 0, 'collect_loss': 0, 'collect_reg_loss': 0,
                       'backward_loss': 0, 'backward_reg_loss': 0, 'each_client_step': 0, 'server_step': 0, 'evaluate': 0}

        for i in maybe_tqdm(range(0, dataset.user_cnt, args.batch_clients), args.log_time, total=num_batches, leave=False, desc='Batches'):

            # Collect mixed embeddings
            stage_start_time = time.time()
            users_emb = server.collect_user_mixed_emb(args.alpha, args.alpha_user_b_enable) if "sm" in args.model else server.user_emb.weight
            stage_times['collect_mixed_emb'] += time.time() - stage_start_time

            # Prediction and loss collection
            batch_clients_idx = clients_idx[i: i + args.batch_clients]
            batch_train_size = sum([len(server.clients[j].user_b) for j in batch_clients_idx])
            loss = 0.0

            for j in range(dataset.user_cnt):
                server.clients[j].optimizer.zero_grad()
            server.optimizer.zero_grad()

            for j in batch_clients_idx:
                stage_start_time = time.time()
                user_b = server.clients[j].user_b.to(device)
                label = server.clients[j].label.to(device)
                pred = server.clients[j](users_emb, user_b, server.mlp) \
                    if "ncf" in args.model \
                    else server.clients[j](users_emb, user_b)
                stage_times['prediction'] += time.time() - stage_start_time

                stage_start_time = time.time()
                loss += criterion(pred, label)
                stage_times['collect_loss'] += time.time() - stage_start_time

            # Backward Loss
            stage_start_time = time.time()
            loss.backward()
            stage_times['backward_loss'] += time.time() - stage_start_time

            # Collect Regulation Loss
            stage_start_time = time.time()
            reg_loss = 0.0
            for j in (range(dataset.user_cnt) if "sm" in args.model else batch_clients_idx):
                reg_loss += 1e-4 * server.clients[j].emb.weight.norm(2).pow(2) / 2
            reg_loss += 1e-4 * server.user_emb.weight.norm(2).pow(2) / 2
            stage_times['collect_reg_loss'] += time.time() - stage_start_time

            # Backward Regulation Loss
            stage_start_time = time.time()
            reg_loss.backward()
            stage_times['backward_reg_loss'] += time.time() - stage_start_time

            stage_start_time = time.time()
            for j in (range(dataset.user_cnt) if "sm" in args.model else batch_clients_idx):
                server.clients[j].optimizer.step()
            server.optimizer.step()
            stage_times['each_client_step'] += time.time() - stage_start_time

            epoch_loss += loss.item()

        # Evaluation after epoch
        stage_start_time = time.time()
        val_metrics = evaluate(server, args.top_k, sm_mode, args.alpha, mode='val')
        stage_times['evaluate'] += time.time() - stage_start_time

        # Epoch summary
        if args.log_time:
            epoch_time = time.time() - epoch_start_time
            formatted_stage_times = {k: f"{v:.3f}" for k, v in stage_times.items()}
            print(f"Epoch {epoch}: time={epoch_time:.2f}s, stages={formatted_stage_times}")

        # Record current epoch results
        results.append({
            'epoch': epoch,
            'loss': epoch_loss / server.train_size,
            'val_metrics': val_metrics
        })

        print(f"Epoch {epoch}: [train] loss={results[-1]['loss']:.6f}, [val] "
              f"{', '.join([f'{k}={v:.6f}' for k,v in val_metrics.items()])}")

        # Track performance and check for early stopping
        current_val_sum = sum(val_metrics.values())  # Sum all metrics
        performance_track.append(current_val_sum)

        # If best performance, save model state and evaluate on test set
        if current_val_sum > best_val_performance:
            best_val_performance = current_val_sum
            best_epoch = epoch
            best_state_dict = {
                'server': server.state_dict(),
                'clients': [client.state_dict() for client in server.clients]
            }
            # Immediately evaluate on test set
            test_metrics = evaluate(server, args.top_k, sm_mode, args.alpha, mode='test')
            print(f"New best model! Test metrics - "
                  f"{', '.join([f'{k}: {v:.6f}' for k,v in test_metrics.items()])}")

        # Check for early stopping
        if len(performance_track) > 5:
            # Check if performance has decreased consecutively for 5 epochs
            is_decreasing = True
            for i in range(len(performance_track)-1, len(performance_track)-5, -1):
                if performance_track[i] >= performance_track[i-1]:
                    is_decreasing = False
                    break
            
            # Check if no improvement for 10 epochs
            no_improvement = False
            if epoch - best_epoch >= 10:
                no_improvement = True

            if is_decreasing or no_improvement:
                stop_reason = "consecutive decrease" if is_decreasing else "no improvement"
                print(f"Early stopping triggered due to {stop_reason}.")
                break

        # After each epoch's training, step the schedulers
        server_scheduler.step()
        for client in server.clients:
            client.scheduler.step()
        
        # Print current learning rate (optional)
        if epoch % args.lr_decay_epochs == 0:
            print(f"Learning rate adjusted to: {server.optimizer.param_groups[0]['lr']:.6f}")

    # Calculate maximum values for each metric on validation set
    max_val_metrics = {}
    metric_names = results[-1]['val_metrics'].keys()
    for metric_name in metric_names:
        max_val_metrics[metric_name] = max(
            entry['val_metrics'][metric_name] 
            for entry in results[1:]
        )

    # Calculate privacy factor after training
    final_js_self = test_metrics['js_self']
    final_js_other = test_metrics['js_other']
    
    js_self_ratio = final_js_self / initial_js_self if initial_js_self != 0 else float('inf')
    js_other_ratio = final_js_other / initial_js_other if initial_js_other != 0 else float('inf')
    privacy_factor = js_self_ratio / js_other_ratio if js_other_ratio != 0 else float('inf')
    
    print(f"Privacy Factor Analysis:")
    print(f"Initial JS Self: {initial_js_self:.6f}, Final JS Self: {final_js_self:.6f}, Ratio: {js_self_ratio:.6f}")
    print(f"Initial JS Other: {initial_js_other:.6f}, Final JS Other: {final_js_other:.6f}, Ratio: {js_other_ratio:.6f}")
    print(f"Privacy Factor: {privacy_factor:.6f}")

    # Save results
    output_dict = {
        "settings": ",".join([f"{attr}={val}" for attr, val in args.__dict__.items()]),
        "best_epoch": best_epoch,
        "max_val_metrics": max_val_metrics,
        "best_test_metrics": test_metrics,
        "metrics_history": results,
        "privacy_analysis": {
            "initial_js_self": initial_js_self,
            "final_js_self": final_js_self,
            "initial_js_other": initial_js_other,
            "final_js_other": final_js_other,
            "js_self_ratio": js_self_ratio,
            "js_other_ratio": js_other_ratio,
            "privacy_factor": privacy_factor
        }
    }

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"results/{args.alpha_user_b_enable}_{args.alpha}_{args.neg_ratio}_{args.dataset}_{args.model}_{current_time}.json"
    with open(file_name, "w") as f:
        json.dump(output_dict, f, indent=4)
