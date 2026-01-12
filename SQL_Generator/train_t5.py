import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
from transformers import GenerationConfig
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

BEST_F1 = {
    'ft': .65,
    'scr': -1
}

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # best run .01 lr, 5 epochs, 1 warmup epoch, freeze encoder, 3 beams (.65 F1, .022 dev loss)
    # first try the same above but 10 epochs 2 2 .002 lr
    # try .001 with all freeze combonations for 4 epochs 1 warmup
    # run with 10 epochs 2 warmups 
    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    parser.add_argument('--freeze_encoder', action='store_true', help="Freeze encoder weights")
    parser.add_argument('--freeze_embeddings', action='store_true', help="Freeze shared parameters")
    parser.add_argument('--custom_tokenizer', action='store_true', help="Use custom tokenizer")
    parser.add_argument('--test_generate', action='store_true', help="Use custom tokenizer")
    parser.add_argument('--from_checkpoint', action='store_true')

    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--num_beams', type=int, default=3)

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=3,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=10,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=5,
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    args = parser.parse_args()
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{args.experiment_name}_dev.pkl')

    for epoch in range(args.max_n_epochs):
        print("epoch: " + str(epoch))
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        if args.from_checkpoint: 
            eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(args, model, dev_loader,
                                                                            gt_sql_path, model_sql_path,
                                                                            gt_record_path, model_record_path)
            print(f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
            print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

            if args.use_wandb:
                result_dict = {
                    'train/loss' : tr_loss,
                    'dev/loss' : eval_loss,
                    'dev/record_f1' : record_f1,
                    'dev/record_em' : record_em,
                    'dev/sql_em' : sql_em,
                    'dev/error_rate' : error_rate,
                }
                wandb.log(result_dict, step=epoch)

            if record_f1 > BEST_F1[model_type]:
                BEST_F1[model_type] = record_f1
                epochs_since_improvement = 0
            else:
                epochs_since_improvement += 1

            save_model(checkpoint_dir, model, best=False)
            if epochs_since_improvement == 0:
                save_model(checkpoint_dir, model, best=True)

            if epochs_since_improvement >= args.patience_epochs:
                break

        else:
            save_model(checkpoint_dir, model, best=True)

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()
    
    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()

        optimizer.step()
        if scheduler is not None: 
            scheduler.step()
        
        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens
        
def eval_epoch(args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path):
    '''
    You must implement the evaluation loop to be using during training. We recommend keeping track
    of the model loss on the SQL queries, the metrics compute_metrics returns (save_queries_and_records should be helpful)
    and the model's syntax error rate. 

    To compute non-loss metrics, you will need to perform generation with the model. Greedy decoding or beam search
    should both provide good results. If you find that this component of evaluation takes too long with your compute,
    we found the cross-entropy loss (in the evaluation set) to be well (albeit imperfectly) correlated with F1 performance.
    '''
    with torch.no_grad():
        model.eval()
        model.to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        eval_loss = 0

        all_model_sql = []
        for encoder_input, encoder_mask, decoder_input, decoder_targets, initial_decoder_inputs in tqdm(dev_loader):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_input = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)
            initial_decoder_inputs = initial_decoder_inputs.to(DEVICE)

            logits = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input,
            )['logits']

            non_pad = decoder_targets != PAD_IDX
            loss = criterion(logits[non_pad], decoder_targets[non_pad])
            eval_loss += loss

            # run beam search 
            model_sql_tokens = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=initial_decoder_inputs,
                max_new_tokens=1024,
                num_beams=args.num_beams,
                eos_token_id=model.config.eos_token_id,
                pad_token_id=model.config.pad_token_id,
                early_stopping=False
            )
            model_sql = dev_loader.dataset.tokenizer.batch_decode(model_sql_tokens, skip_special_tokens=True)
            all_model_sql.extend(model_sql)

        save_queries_and_records(all_model_sql, model_sql_path, model_record_path)
        sql_em, record_em, record_f1, error_msg = compute_metrics(gt_sql_path, model_sql_path, gt_record_path, model_record_path)

        total = len(error_msg)
        num_errors = sum(1 for msg in error_msg if msg.strip() != "")
        error_rate = num_errors / total if total > 0 else 0.0
        
        eval_loss /= len(dev_loader)

    return eval_loss, record_f1, record_em, sql_em, error_rate
        
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    model.eval()
    model.to(DEVICE)

    all_model_sql = []
    print(model_sql_path)
    print(model_record_path)
    for encoder_input, encoder_mask, initial_decoder_inputs in tqdm(test_loader):
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        initial_decoder_inputs = initial_decoder_inputs.to(DEVICE)

        # run beam search 
        model_sql_tokens = model.generate(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=initial_decoder_inputs,
            max_new_tokens=1024,
            num_beams=args.num_beams,
            eos_token_id=model.config.eos_token_id,
            pad_token_id=model.config.pad_token_id,
            early_stopping=False
        )
        model_sql = test_loader.dataset.tokenizer.batch_decode(model_sql_tokens, skip_special_tokens=True)
        all_model_sql.extend(model_sql)

    save_queries_and_records(all_model_sql, model_sql_path, model_record_path)

def main():
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    # Load the data and the modes
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size, args.custom_tokenizer)

    model = initialize_model(args)
    model.to(DEVICE)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))
    
    if not args.test_generate: 
        train(args, model, train_loader, dev_loader, optimizer, scheduler)

    model = load_model_from_checkpoint(args, best=True)
        
    model.eval()
    
    # Dev set
    experiment_name = args.experiment_name
    model_type = 'ft' if args.finetune else 'scr'
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_dev.pkl')

    if not args.test_generate:
        dev_loss, dev_record_em, dev_record_f1, dev_sql_em, dev_error_rate = eval_epoch(args, model, dev_loader,
                                                                                        gt_sql_path, model_sql_path,
                                                                                        gt_record_path, model_record_path)
        print(f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}")
        print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

        checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)

    if not args.test_generate and dev_record_f1 > BEST_F1[model_type]:
        save_model(checkpoint_dir, model, best=True)

    if args.use_wandb:
        result_dict = {
            'dev/loss' : dev_loss,
            'dev/record_f1' : dev_record_f1,
            'dev/record_em' : dev_record_em,
            'dev/sql_em' : dev_sql_em,
        }
        wandb.log(result_dict, step=0)

    # Test set
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_test.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_test.pkl')
    test_inference(args, model, test_loader, model_sql_path, model_record_path)

if __name__ == "__main__":
    main()
