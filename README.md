# Text-to-SQL Generation System

A natural language processing system that converts natural language questions into SQL queries using two complementary approaches: fine-tuned sequence-to-sequence models and large language model prompting.

## Overview

This project implements a Text-to-SQL generation system that takes natural language questions about a flight database and generates corresponding SQL queries. The system supports two main approaches:

1. **T5 Fine-tuning**: Fine-tunes or trains from scratch a T5 (Text-To-Text Transfer Transformer) model for sequence-to-sequence SQL generation
2. **LLM Prompting**: Uses few-shot prompting with Gemma models (Gemma-1.1-2B-IT or CodeGemma-7B-IT) to generate SQL queries

The system evaluates generated queries by executing them against a SQLite database and comparing results using multiple metrics: SQL exact match, record exact match, and record F1 score.

## Tech Stack

- **Deep Learning Framework**: PyTorch 2.1.2
- **NLP Libraries**: 
  - Transformers 4.40.0 (HuggingFace)
  - Tokenizers 0.19.1
- **Models**:
  - T5-small (google-t5/t5-small) for fine-tuning
  - Gemma-1.1-2B-IT and CodeGemma-7B-IT for prompting
- **Database**: SQLite (flight_database.db)
- **Utilities**: 
  - NumPy, tqdm for data processing
  - Weights & Biases (wandb) for experiment tracking
  - BitsAndBytes for model quantization support

## Architecture

### T5-Based Approach

The T5 model uses an encoder-decoder architecture:

- **Encoder**: Processes natural language questions (max length: 128 tokens)
- **Decoder**: Generates SQL queries (max length: 512 tokens)
- **Training Modes**:
  - Fine-tuning from pretrained T5-small
  - Training from scratch with random initialization
- **Features**:
  - Optional encoder/embedding freezing for parameter-efficient training
  - Custom SQL-specific tokenizer support
  - Beam search decoding (configurable beam width)
  - Learning rate scheduling (cosine/linear warmup)

### LLM Prompting Approach

The prompting system uses few-shot learning with Gemma models:

- **Prompt Structure**:
  - System prompt defining the task
  - Database schema information
  - Few-shot examples (k-shot, where k is configurable)
  - Target question
- **Models Supported**:
  - Gemma-1.1-2B-IT (instruction-tuned)
  - CodeGemma-7B-IT (code-specialized)
- **Features**:
  - Optional 4-bit quantization for memory efficiency
  - Batch processing for efficient inference
  - SQL extraction from model responses using regex

### Evaluation Pipeline

1. **SQL Generation**: Models generate SQL queries from natural language
2. **Query Execution**: Generated queries are executed against SQLite database
3. **Result Comparison**: 
   - SQL Exact Match: Character-level comparison
   - Record Exact Match: Set-based comparison of query results
   - Record F1 Score: Precision/recall on returned records
4. **Error Tracking**: Captures and reports SQL syntax/execution errors

## How It Works

### Training T5 Models

```bash
python train_t5.py --finetune --learning_rate 0.01 --num_beams 3 --max_n_epochs 10
```

The training process:
1. Loads natural language questions and SQL pairs from `data/train.nl` and `data/train.sql`
2. Tokenizes inputs (questions) and targets (SQL queries)
3. Trains encoder-decoder model with cross-entropy loss
4. Evaluates on dev set using beam search generation
5. Saves checkpoints and best model weights

### Using LLM Prompting

```bash
python prompting.py --shot 5 --model gemma --quantization
```

The prompting process:
1. Loads schema information from `data/flight_database.schema`
2. Constructs prompts with schema + few-shot examples + question
3. Generates SQL using autoregressive language model
4. Extracts SQL queries from model responses
5. Evaluates by executing queries and comparing results

### Evaluation

```bash
python evaluate.py \
  --predicted_sql results/t5_ft_dev.sql \
  --predicted_records records/t5_ft_dev.pkl \
  --development_sql data/dev.sql \
  --development_records records/ground_truth_dev.pkl
```

## Project Structure

```
├── data/                    # Dataset files
│   ├── train.nl, train.sql  # Training data
│   ├── dev.nl, dev.sql      # Development data
│   ├── test.nl              # Test data
│   ├── flight_database.db   # SQLite database
│   └── flight_database.schema # Database schema
├── results/                 # Generated SQL queries
├── records/                 # Query execution results (pickle)
├── checkpoints/             # Model checkpoints
├── tokenizers/              # Custom tokenizers
├── train_t5.py             # T5 training script
├── prompting.py            # LLM prompting script
├── evaluate.py             # Evaluation script
├── utils.py                # Utility functions (metrics, DB execution)
├── t5_utils.py             # T5 model utilities
├── load_data.py            # Data loading utilities
└── prompting_utils.py      # Prompting utilities
```

## Key Features

- **Dual Approach**: Compare fine-tuning vs. prompting strategies
- **Flexible Training**: Support for fine-tuning, from-scratch training, and parameter freezing
- **Robust Evaluation**: Multiple metrics and error handling for SQL execution
- **Custom Tokenization**: Optional SQL-specific tokenizer for improved vocabulary
- **Experiment Tracking**: Weights & Biases integration for monitoring training
- **Efficient Inference**: Batch processing and optional model quantization

## Environment Setup

It's highly recommended to use a virtual environment:

```bash
conda create -n sql_gen python=3.10
conda activate sql_gen
pip install -r requirements.txt
```

## Notes

- The system is designed for offline/local execution and is not hosted as a web service
- Requires GPU support (CUDA) for efficient training and inference, though CPU fallback is available
- Database queries are executed in parallel using thread pools for faster evaluation
- Model checkpoints are saved locally in the `checkpoints/` directory
