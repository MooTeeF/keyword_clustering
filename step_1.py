import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import string

import pandas as pd
import openai
import nltk
from tqdm import tqdm


BRANDS = set([
    'nordik', 'firoon', 'verdun', 'skyrim', 'lipton', 'firon',
])

normalization_mappings = {
    'windows': 'window',
    'doors': 'door',
}


PUNCT_TRANSLATOR = str.maketrans('', '', string.punctuation)


def normalize_keyword(keyword: str) -> str:
    """Normalize keywords by applying predefined mappings."""
    keyword = keyword.translate(PUNCT_TRANSLATOR)
    words = keyword.lower().split()
    normalized_words = [normalization_mappings.get(word, word) for word in words]
    return ' '.join(normalized_words)


def load_and_clean_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file into a pandas DataFrame. (Remove duplicates, validate) columns: ['Keyword', 'Volume']"""
    df = pd.read_csv(file_path)
    # validate columns
    if 'Keyword' not in df.columns or 'Volume' not in df.columns:
        raise ValueError("CSV file must contain 'Keyword' and 'Volume' columns.")
    df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce').fillna(0)
    # drop duplicates
    df = df.drop_duplicates(subset=['Keyword']).reset_index(drop=True)

    # normalize keywords
    df['Keyword'] = df['Keyword'].apply(normalize_keyword)

    # consolidate duplicates after normalization
    df = df.groupby('Keyword', as_index=False).agg({'Volume': 'sum'})

    # detect if any brand from BRANDS is in the keyword, considering both substring containment and edit distance
    df['IsBrand'] = df['Keyword'].str.lower().apply(
        lambda x: any(
            any(nltk.edit_distance(word.lower(), brand.lower()) <= 1 for brand in BRANDS)
            for word in x.split()
        )
    )
    return df


def generate_embeddings(keywords: list[str], openai_client: openai.OpenAI) -> list[list[float]]:
    """Generate embeddings for a list of keywords using openai's text-embedding-3-small"""
    response = openai_client.embeddings.create(
        input=keywords,
        model="text-embedding-3-small",
    )
    embeddings = [data.embedding for data in response.data]
    return embeddings


def generate_embeddings_parallel(keywords: list[str], openai_api_key: str, batch_size: int = 1000) -> list[list[float]]:
    """Generate embeddings for a list of keywords in parallel openai's text-embedding-3-small (Split into batches)"""
    openai_client = openai.OpenAI(api_key=openai_api_key)
    with ThreadPoolExecutor() as executor:
        func = partial(generate_embeddings, openai_client=openai_client)
        batches = [keywords[i:i + batch_size] for i in range(0, len(keywords), batch_size)]
        embeddings = list(tqdm(executor.map(func, batches),
                               desc="Embedding batches", total=len(batches)))
    return [emb for batch in embeddings for emb in batch]


def write_output_csv(df: pd.DataFrame, embeddings: list[list[float]], output_file: str):
    """Write the DataFrame with embeddings to a CSV file."""
    df['Embedding'] = embeddings
    df.to_csv(output_file, index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings for keywords in a CSV file.")
    parser.add_argument("--input_csv", type=str,
                        help="Path to the input CSV file containing keywords.",
                        default="./data/ahref.csv")
    parser.add_argument("--output_csv", type=str,
                        help="Path to the output CSV file to save keywords with embeddings.",
                        default="./data/ahref_with_embeddings.csv")
    parser.add_argument("--api_key", type=str,
                        help="OpenAI API key.",
                        required=True)
    args = parser.parse_args()

    df = load_and_clean_data(args.input_csv)
    keywords = df['Keyword'].tolist()
    embeddings = generate_embeddings_parallel(keywords, args.api_key)
    write_output_csv(df, embeddings, args.output_csv)
    print(f"Embeddings written to {args.output_csv}")

if __name__ == "__main__":
    main()
