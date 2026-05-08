import torch
from tqdm import tqdm
from utils.commn import get_local_rank
import numpy as np
device = torch.device(f'cuda:{get_local_rank()}' if torch.cuda.is_available() else 'cpu')
import wandb

def train_onepart(cfg, model, train_loader, optimizer, scheduler, epoch, time_counter, criterion, is_master):
    model.train()
    loss_all = []

    
    pbar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}/{cfg.num_epochs}", leave=False)
    for batch_num, (x, y) in enumerate(pbar):

        x = x.to(device)
        y = y.to(device)


        if y.dim() == 2:
            y = y.unsqueeze(-1)
        optimizer.zero_grad() 

        loss = criterion(model(x, y), y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        loss_all.append(loss.item())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        if is_master and batch_num % 10 == 0:
            if wandb.run is not None:
                current_lr = optimizer.param_groups[0]['lr']
                wandb.log({
                    "batch_loss": loss.item(),
                    "learning_rate": current_lr,
                    "epoch": epoch  # We can log epoch here too
                })
        '''
        if batch_num % cfg.display_interval == 0:
            cfg.logger.info(
                '[LOCAL_RANK %d Epoch %d Batch %d ] ||| [lr: %.6f] [Loss: %.4f]  ||| LeftTime %s MaxMemory %dMB' %
                (get_local_rank(),
                 epoch,
                 batch_num,
                 optimizer.param_groups[0]['lr'],
                 loss.item(),
                 time_counter.step(epoch + 1, batch_num),
                 torch.cuda.max_memory_allocated(device) / 1024 ** 2))
        '''
    return  model, optimizer, scheduler, loss_all

def valid(cfg, model, valid_loader, epoch, criterion):
    model.eval()
    raw_model = model.module if hasattr(model, 'module') else model
    loss_all = []
    with torch.no_grad():
        pbar = tqdm(valid_loader, desc=f'Valid Epoch {epoch}', ncols=100)
        for batch_num, (x, y) in enumerate(pbar):

            x = x.to(device)
            y = y.to(device)
            if hasattr(raw_model, 'predict_autoregressive'):
                outputs = raw_model.predict_autoregressive(x)
            else:
                outputs = model(x) # MLP 直接走 forward

            #---维度强制对齐---
            if outputs.dim() == 3:
                outputs = outputs.squeeze(-1)
            if y.dim() == 3:
                y = y.squeeze(-1)
            
            loss = criterion(outputs, y)
            loss_all.append(loss.item())

            pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})

    return loss_all, outputs, y