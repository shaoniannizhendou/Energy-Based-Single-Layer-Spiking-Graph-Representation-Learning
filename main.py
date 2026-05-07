import os
import argparse
import copy
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch_geometric.loader import NeighborLoader

from utils import set_seed
from model import StrictSGET
from data import get_dataset


def main(args):
    set_seed(args.seed)
    amp_enabled = torch.cuda.is_available()
    
    # --- CUDA ---
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.device}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')
        



    data, num_features, num_classes = get_dataset(args.dataset, args.data_path)


    is_large_graph = data.num_nodes > 500000
    if is_large_graph:
        
        train_loader = NeighborLoader(data, num_neighbors=[15, 10,5], batch_size=2048, input_nodes=data.train_mask, shuffle=True)

        eval_loader = NeighborLoader(data, num_neighbors=[15, 10,5], batch_size=4096, shuffle=False)
    else:
        data = data.to(device)
    print(args.use_I2)


    model = StrictSGET(
        in_features=num_features, 
        num_classes=num_classes, 
        hidden_dim=args.hidden_dim, 
        time_steps=args.time_steps,
        dt=args.dt,
        tau=args.tau,
        dropout_p=args.dropout,                 
        hidden_dropout_p=args.hidden_dropout,    
        use_I2=args.use_I2,
        energy_mode=args.energy_mode,
        use_external=args.use_external,
        use_internal=args.use_internal,
        use_attention=args.use_attention,
        use_hopfield=args.use_hopfield,
        forward_threshold=args.forward_threshold,
        use_checkpoint=args.use_checkpoint,
        use_hidden_spike=args.use_hidden_spike,
    ).to(device)
    

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    

    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)


    def train(current_alpha, current_epoch=0):
        model.train()
        total_loss = 0
        
        if is_large_graph:

            batch_pbar = tqdm(train_loader, desc=f"Epoch {current_epoch} (Train)", leave=False)
            for batch in batch_pbar:
                batch = batch.to(device)
                optimizer.zero_grad()
                

                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    out = model(batch, alpha=current_alpha)

                    batch_size = batch.batch_size
                    loss = F.nll_loss(out[:batch_size], batch.y[:batch_size])
                    
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                
                total_loss += loss.item()

                batch_pbar.set_postfix({'Batch Loss': f'{loss.item():.4f}'})
                
            return total_loss / len(train_loader)
        else:
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                out = model(data, alpha=current_alpha)
                loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            return loss.item()

    def test(current_alpha, compute_test=False, current_epoch=0):
        model.eval()
        with torch.no_grad():
            if is_large_graph:
              
                preds_all = []
                ys_all = []
                
        
                eval_pbar = tqdm(eval_loader, desc=f"Epoch {current_epoch} (Eval)", leave=False)
                for batch in eval_pbar:
                    batch = batch.to(device)
    
                    with torch.cuda.amp.autocast(enabled=amp_enabled):
                        out = model(batch, alpha=current_alpha)
                    pred = out[:batch.batch_size].argmax(dim=1)
                    
                    preds_all.append(pred)
                    ys_all.append(batch.y[:batch.batch_size])
                
              
                pred = torch.cat(preds_all, dim=0)
                y_eval = torch.cat(ys_all, dim=0)
                
                train_mask = data.train_mask.to(device)
                val_mask = data.val_mask.to(device)
                test_mask = data.test_mask.to(device)
            else:
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    out = model(data, alpha=current_alpha)
                pred = out.argmax(dim=1)  
                

                y_eval = data.y.to(device)
                train_mask = data.train_mask.to(device)
                val_mask = data.val_mask.to(device)
                test_mask = data.test_mask.to(device)
            
            train_acc = int((pred[train_mask] == y_eval[train_mask]).sum()) / max(1, int(train_mask.sum()))
            val_acc = int((pred[val_mask] == y_eval[val_mask]).sum()) / max(1, int(val_mask.sum()))
            
            if compute_test:
                test_acc = int((pred[test_mask] == y_eval[test_mask]).sum()) / max(1, int(test_mask.sum()))
                return train_acc, val_acc, test_acc
            
            return train_acc, val_acc

    
    best_val_acc = 0.0
    best_epoch = 0
    best_model_weights = None
    
    pbar = tqdm(range(1, args.epochs + 1), desc="traning", unit="epoch")
    for epoch in pbar:
        loss = train(args.alpha, current_epoch=epoch)

        train_acc, val_acc = test(args.alpha, compute_test=False, current_epoch=epoch)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_weights = copy.deepcopy(model.state_dict())
        
        pbar.set_postfix({
            'Loss': f'{loss:.4f}',
            'Train': f'{train_acc:.4f}',
            'Val': f'{val_acc:.4f}',
            'Best Val': f'{best_val_acc:.4f}'
        })
        if args.report_interval > 0 and (epoch % args.report_interval == 0 or epoch == args.epochs):
            print(
                f"[REPORT] {epoch}/{args.epochs} "
                f"Loss={loss:.4f} Train={train_acc:.4f} Val={val_acc:.4f} BestVal={best_val_acc:.4f}",
                flush=True,
            )

    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)
        
    best_train_acc, best_val_acc_check, final_test_acc = test(args.alpha, compute_test=True, current_epoch="Final")

    traj = model.energy_trajectory
    if len(traj) > 0:
        traj_str = " -> ".join([f"{e:.4f}" for e in traj[-min(10, len(traj)):]]) 

    

    print(f'📊 train acc: {best_train_acc:.4f}')
    print(f'🛡️ val acc: {best_val_acc_check:.4f}')
    print(f'🏅 test acc: {final_test_acc:.4f}')




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StrictSGET Hyperparameters Configuration")
    parser.add_argument('--dataset', type=str, default='CiteSeer', choices=['Photo', 'Computers', 'Cora', 'CiteSeer', 'PubMed', 'CS', 'Physics', 'arXiv'])
    parser.add_argument('--data_path', type=str, default='/data')
    parser.add_argument('--device', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--time_steps', type=int, default=8) 
    parser.add_argument('--dt', type=float, default=1)
    parser.add_argument('--tau', type=float, default=2.0)
    parser.add_argument('--alpha', type=float, default=2.0)
    parser.add_argument('--forward_threshold', type=str, default='hard', choices=['hard', 'soft'])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--hidden_dropout', type=float, default=0) # 
    parser.add_argument('--use_I2', type=int,default=1)
    parser.add_argument('--energy_mode', type=str, default='continuous', choices=['continuous', 'discrete'])
    parser.add_argument('--use_external', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_internal', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_attention', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_hopfield', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_hidden_spike', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_checkpoint', type=int, default=1, choices=[0, 1])
    # parser.add_argument('--skip_visualization', action='store_true')
    parser.add_argument('--report_interval', type=int, default=0)

    args = parser.parse_args()
    main(args)
