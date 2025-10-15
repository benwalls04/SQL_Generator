import os

import torch

import transformers
from transformers import T5ForConditionalGeneration, T5Config
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import wandb

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def setup_wandb(args):
    wandb.init(
        entity="benwalls2004-ohio-state-buckeyes",
        project="SQL generation",
        config={
            "learning_rate": args.learning_rate,
            "num_beams": args.num_beams,
            "batch_size": args.batch_size, 
            "warmup_epochs": args.num_warmup_epochs,
            "weight_decay": args.weight_decay,
            "freeze_encoder": args.freeze_encoder,
            "freeze_embeddings": args.freeze_embeddings
        },
    )

def initialize_model(args):
    if args.finetune:
        if not args.from_checkpoint: 
            model = T5ForConditionalGeneration.from_pretrained("google-t5/t5-small")
        else: 
            model_type = 'ft' if args.finetune else 'scr'
            model = load_model_from_checkpoint(args, best=True)

        if args.freeze_encoder: 
            for param in model.encoder.parameters():
                param.requires_grad = False

        if args.freeze_embeddings:
            for param in model.shared.parameters():
                param.requires_grad = False

        return model
    else:
        config = T5Config.from_pretrained("google-t5/t5-small")
        model = T5ForConditionalGeneration(config)
        return model

def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass

def save_model(checkpoint_dir, model, best):
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        checkpoint_dir, "best_model.pt" if best else "last_model.pt"
    )

    torch.save(model.state_dict(), checkpoint_path)


def load_model_from_checkpoint(args, best):
    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    
    checkpoint_path = os.path.join(
        checkpoint_dir, "best_model.pt" if best else "last_model.pt"
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

    model = T5ForConditionalGeneration.from_pretrained("google-t5/t5-small")
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))

    return model

def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)        
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler

def initialize_optimizer(args, model):
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        pass

    return optimizer
        
def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError

def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    # Add model specific parameters (defined with nn.Parameter) since they are not in any child.
    result += list(model._parameters.keys())
    return result

