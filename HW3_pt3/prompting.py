import os, argparse, random
from tqdm import tqdm

import torch
from transformers import GemmaTokenizerFast, GemmaForCausalLM
from transformers import GemmaTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

from utils import set_random_seeds, compute_metrics, save_queries_and_records, compute_records
from prompting_utils import read_schema, extract_sql_query, save_logs
from load_data import load_prompting_data

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu') # you can add mps

def get_args():
    '''
    Arguments for prompting. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(
        description='Text-to-SQL experiments with prompting.')

    parser.add_argument('-s', '--shot', type=int, default=0,
                        help='Number of examples for k-shot learning (0 for zero-shot)')
    parser.add_argument('-p', '--ptype', type=int, default=0,
                        help='Prompt type')
    parser.add_argument('-m', '--model', type=str, default='gemma',
                        help='Model to use for prompting: gemma (gemma-1.1-2b-it) or codegemma (codegemma-7b-it)')
    parser.add_argument('-q', '--quantization', action='store_true',
                        help='Use a quantized version of the model (e.g. 4bits)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed to help reproducibility')
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")
    parser.add_argument('--save_examples', action='store_true', help="Do we save examples from the seed")
    parser.add_argument('--load_examples', action='store_true', help="Do we save examples from the seed")

    args = parser.parse_args()
    return args

def save_examples(seed, shot, examples, ):
    output_path = os.path.join("results/gemma_best_examples.sql")

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"\n=== Seed {seed} ===\n\n")

        if examples and shot > 0:
            chosen_examples = random.sample(examples, k=min(shot, len(examples)))
            for q, sql in chosen_examples:
                f.write(f"{q.strip()}\n")
                f.write(f"{sql.strip()};\n\n")


def create_prompt(sentence, k, schema_information, examples=None):
    system_prompt = (
        "You are a helpful AI assistant that converts natural language questions into SQL queries. "
        "You must output only the SQL query — do not repeat the question or include explanations.\n\n"
    )

    schema_prompt = (
        "Database schema:\n"
        "Below is a list of all the names of the all tables in the database\n"
        f"{schema_information}\n\n"
    )

    few_shot_examples_text = ""
    if examples and k > 0:
        chosen_examples = random.sample(examples, k=min(k, len(examples)))
        for i, (q, sql) in enumerate(chosen_examples, 1):
            few_shot_examples_text += (
                f"### Example {i}\n"
                f"Question: {q}\n"
                f"SQL: {sql};\n\n"
            )

    final_question = (
        "### Now your turn\n"
        "You must generate only a valid SQL query based on the given question that can be executed in this database. "
        "Do not include any text other than SQL.\n\n"
        f"Question: {sentence}\n"
        "SQL:"
    )

    # Combine everything
    full_prompt = system_prompt + few_shot_examples_text + final_question
    return full_prompt


def exp_kshot(tokenizer, model, inputs, outputs, k, examples=None):
    '''
    k-shot prompting experiments using the provided model and tokenizer.
    Inputs:
        * tokenizer
        * model
        * inputs (List[str]): A list of text strings (the questions)
        * outputs (List[str]): Ground truth SQL queries (only used for dev)
        * k (int): Number of examples for k-shot prompting
        * examples (List[Tuple[str, str]]): Few-shot (question, SQL) pairs
    '''
    model.eval() 
    batch_size=16
    
    schema_path = os.path.join("data/flight_database.schema")
    schema_prompt = read_schema(schema_path)

    raw_outputs = []
    extracted_queries = []

    max_length=64

    # Loop over inputs in batches
    for i in tqdm(range(0, len(inputs), batch_size), desc="Generating"):
        batch_sentences = inputs[i:i + batch_size]

        # Build prompts for this batch
        batch_prompts = [create_prompt(sentence, k, schema_prompt, examples=examples) for sentence in batch_sentences]

        encodings = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
        ).to(DEVICE)

        with torch.inference_mode():
            batch_outputs = model.generate(
                **encodings,
                max_new_tokens=512, 
                num_beams=3
            )

        # Decode and extract each response
        for j, output in enumerate(batch_outputs):
            prompt_len = encodings["input_ids"][j].shape[0]
            generated_tokens = output[prompt_len:]

            response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            raw_outputs.append(response)

            extracted_query = extract_sql_query(response)
            extracted_queries.append(extracted_query)
            print(f"\n\n")
    

    return raw_outputs, extracted_queries

def eval_outputs(model_sql_queries, gt_sql_path, model_sql_path, gt_record_path, model_record_path):

    save_queries_and_records(model_sql_queries, model_sql_path, model_record_path)

    sql_em, record_em, record_f1, error_msg = compute_metrics(gt_sql_path, model_sql_path, gt_record_path, model_record_path)

    total = len(error_msg)
    num_errors = sum(1 for msg in error_msg if msg.strip() != "")
    error_rate = num_errors / total if total > 0 else 0.0

    return sql_em, record_em, record_f1, error_msg, error_rate


def initialize_model_and_tokenizer(model_name, to_quantize=False):
    '''
    Args:
        * model_name (str): Model name ("gemma" or "codegemma").
        * to_quantize (bool): Use a quantized version of the model (e.g. 4bits)
    
    To access to the model on HuggingFace, you need to log in and review the 
    conditions and access the model's content.
    '''
    if model_name == "gemma":
        model_id = "google/gemma-1.1-2b-it"
        tokenizer = GemmaTokenizerFast.from_pretrained(model_id)
        # Native weights exported in bfloat16 precision, but you can use a different precision if needed
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto" 
        ).to(DEVICE)
    elif model_name == "codegemma":
        model_id = "google/codegemma-7b-it"
        tokenizer = GemmaTokenizer.from_pretrained(model_id)
        if to_quantize:
            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4", # 4-bit quantization
            )
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16,
                                                        config=nf4_config).to(DEVICE)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16).to(DEVICE)
    return tokenizer, model


def main():
    '''
    Note: this code serves as a basic template for the prompting task. You can but 
    are not required to use this pipeline.
    You can design your own pipeline, and you can also modify the code below.
    '''
    args = get_args()
    shot = args.shot
    ptype = args.ptype
    model_name = args.model
    to_quantize = args.quantization
    experiment_name = args.experiment_name

    # best seeds - 1 (.44), 16(.425), 15 (.41) 42 (.4)
    # 1: (.39, 39%) 16: (.38, 34%), 17: (.37, 28%)

    # best seeds (2nd)
    # 5: (.46, 40%), 15: (.42, 28%), 16: (.42, 28%)
    set_random_seeds(args.seed)

    data_folder = 'data'
    train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)
    
    few_shot_examples = None 

    if args.load_examples:
        example_file = os.path.join("results/gemma_best_examples.sql")
        all_examples = []

        # Load all examples from the file
        with open(example_file, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        for i in range(0, len(lines), 3):
            train_text = lines[i].strip()
            sql_query = lines[i + 1].strip()
            all_examples.append((train_text, sql_query))

        few_shot_examples = all_examples[:args.shot]

        print(f"Using {len(few_shot_examples)} examples for {args.shot}-shot prompting.")
    else: 
        few_shot_examples = None
        if shot > 0:
            combined_train = list(zip(train_x, train_y))
            few_shot_examples = random.sample(combined_train, k=min(shot, len(combined_train)))
            print(f"Using {len(few_shot_examples)} examples for {shot}-shot prompting.")

    if args.save_examples and not args.load_examples:
        save_examples(args.seed, args.shot, few_shot_examples)
        print("save examples")
   
    data_folder = 'data'
    train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

    # Model and tokenizer
    tokenizer, model = initialize_model_and_tokenizer(model_name, to_quantize)

    for eval_split in ["dev", "test"]:
        eval_x, eval_y = (dev_x, dev_y) if eval_split == "dev" else (test_x, None)

        raw_outputs, extracted_queries = exp_kshot(tokenizer, model, eval_x, eval_y, shot, examples=few_shot_examples)

        gt_sql_path = os.path.join(f'data/{eval_split}.sql')
        gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
        model_sql_path = os.path.join(f'results/gemma_{experiment_name}_{eval_split}.sql')
        model_record_path = os.path.join(f'records/gemma_{experiment_name}_{eval_split}.pkl')
        
        if eval_split == "dev":
            sql_em, record_em, record_f1, model_error_msgs, error_rate = eval_outputs(
                model_sql_queries=extracted_queries,
                gt_sql_path=gt_sql_path,       
                model_sql_path=model_sql_path,     
                gt_record_path=gt_record_path,
                model_record_path=model_record_path
            )
            print(f"{eval_split} set results: ")
            print(f"Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
            print(f"{eval_split} set results: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

            # Save logs, if needed
            # log_path = "" # to specify
            # save_logs(log_path, sql_em, record_em, record_f1, model_error_msgs)
        else:
            save_queries_and_records(extracted_queries, model_sql_path, model_record_path)


if __name__ == "__main__":
    main()