from collections import Counter
from itertools import chain
from transformers import AutoTokenizer

# Load old tokenizer
old_tokenizer = AutoTokenizer.from_pretrained("t5-small")

# Step 1: Read the files into lists
with open("data/train.nl", "r") as f:
    train_inputs = [line.strip() for line in f.readlines() if line.strip()]

with open("data/train.sql", "r") as f:
    train_outputs = [line.strip() for line in f.readlines() if line.strip()]

combined_corpus = train_inputs + train_outputs

training_corpus = (line for line in combined_corpus)

tokenizer = old_tokenizer.train_new_from_iterator(training_corpus, vocab_size=12000)
tokenizer.save_pretrained("tokenizers/sql_tokenizer")

