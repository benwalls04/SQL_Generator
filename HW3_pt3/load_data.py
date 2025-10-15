import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from utils import compute_records

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
EOS_IDX = 1
BOS_TOKEN = "<extra_id_0>"

class T5Dataset(Dataset):
    def __init__(self, data_folder, split, custom_tokenizer=False):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        if custom_tokenizer:
            tokenizer = T5TokenizerFast.from_pretrained("tokenizers/sql_tokenizer")
        else: 
            tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        
        self.encodings, self.labels = self.process_data(data_folder, split, tokenizer)
        self.split = split
        self.tokenizer = tokenizer

    def process_data(self, data_folder, split, tokenizer):
        instructions_path = os.path.join(f"{data_folder}/{split}.nl")

        encoder_inputs = load_lines(instructions_path)

        encodings = tokenizer(
            encoder_inputs,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = None
        if split != "test":
            sql_path = os.path.join(f"{data_folder}/{split}.sql")

            with open(sql_path, "r") as f:
                decoder_inputs = [f"{BOS_TOKEN} {line.strip()}" for line in f]

            labels = tokenizer(
                decoder_inputs,       
                max_length=512,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
                add_special_tokens=True
            )
        else: 
            bos_ids = torch.full(
                (len(encoder_inputs), 1),
                tokenizer.convert_tokens_to_ids(BOS_TOKEN),
                dtype=torch.long
            )
            labels = {"input_ids": bos_ids}
            
        return encodings, labels
    
    def __len__(self):
        return len(self.encodings['input_ids'])

    def __getitem__(self, idx):

        return {
            "input_ids": self.encodings['input_ids'][idx],
            "attention_mask": self.encodings['attention_mask'][idx],
            "label_ids": self.labels['input_ids'][idx],
        }

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoded (only to be used in evaluation)
    '''
    encoder_ids = torch.stack([e["input_ids"] for e in batch])
    encoder_mask = torch.stack([e["attention_mask"] for e in batch])
    labels = torch.stack([e["label_ids"] for e in batch])

    decoder_inputs = labels[:, :-1].clone()
    decoder_targets = labels[:, 1:].clone()
    decoder_targets[decoder_targets == PAD_IDX] = -100

    initial_decoder_inputs = decoder_inputs[:, 0].unsqueeze(1)

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = torch.stack([e["input_ids"] for e in batch])
    encoder_mask = torch.stack([e["attention_mask"] for e in batch])
    initial_decoder_inputs = torch.stack([e["label_ids"][0] for e in batch]).unsqueeze(1)

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split, custom_tokenizer=False):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split, custom_tokenizer)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size, custom_tokenizer=False):
    train_loader = get_dataloader(batch_size, "train", custom_tokenizer)
    dev_loader = get_dataloader(test_batch_size, "dev", custom_tokenizer)
    test_loader = get_dataloader(test_batch_size, "test", custom_tokenizer)
    
    return train_loader, dev_loader, test_loader

def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x_path = os.path.join(f'{data_folder}/train.nl')
    train_y_path = os.path.join(f'{data_folder}/train.sql')
    dev_x_path = os.path.join(f'{data_folder}/dev.nl')
    dev_y_path = os.path.join(f'{data_folder}/dev.sql')
    test_x_path = os.path.join(f'{data_folder}/test.nl')

    train_x = load_lines(train_x_path)
    train_y = load_lines(train_y_path)
    dev_x = load_lines(dev_x_path)
    dev_y = load_lines(dev_y_path)
    test_x = load_lines(test_x_path)
    
    return train_x, train_y, dev_x, dev_y, test_x