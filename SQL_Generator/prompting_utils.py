import os
import re
import json


def read_schema(schema_path):
    '''
    Read the .schema file
    '''
    with open(schema_path, "r") as f:
        schema = json.load(f)
        
    ents = schema.get("ents", {})
    links = schema.get("links", {})
    prompt_lines = []

    prompt_lines = list(ents.keys())

    # for table_name, fields in ents.items():
    #     field_strings = list(fields.keys())
    #     prompt_lines.append(f"{table_name}: {', '.join(field_strings)}")

    #     # Add foreign key info if it exists
    #     # foreign_keys = links.get(table_name, {})
    #     # if foreign_keys:
    #     #     fk_lines = [f"{fk_field} -> {ref_table}.<primary_key>" 
    #     #                 for ref_table, fk_field in foreign_keys.items()]
    #     #     prompt_lines.append(f"Foreign Keys: {', '.join(fk_lines)}")  
    
    prompt_lines.append("")
    final_schema_prompt = ", ".join(prompt_lines)
    return final_schema_prompt


def extract_sql_query(response):
    """
    Extracts the SQL query from the model's response string.
    """
    match = re.search(r"(SELECT|WITH).*?;", response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(0).strip()
    else:
        return response.strip()  

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\nRecord EM: {record_em}\nRecord F1: {record_f1}\nModel Error Messages: {error_msgs}\n")