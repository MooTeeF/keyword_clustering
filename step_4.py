import argparse
from dataclasses import dataclass
import json
import string
import warnings

from openai import OpenAI
import pandas as pd
from pydantic import BaseModel

from prompt_runner import BasePromptConfig, PromptPair, PromptRunner, PromptRunnerConfig


class NoiseKewords(BaseModel):
    rationale: str
    """A rationale explaining the main theme and why these keywords are considered noise."""
    main_theme: str
    """The main coherent theme identified for the keyword group."""
    noise_keywords: list[str]
    """A list of keywords identified as noise."""


@dataclass
class PromptConfig(BasePromptConfig):

    system_message: str = "You are a helpful assistant that clean-up a list of keywords to form a coherent topic group for high-quality content."

    user_message_template: str = """You are given keywords that should form a coherent topic group for creating high-quality content about **windows, doors, replacement services, installation, materials, styles, energy efficiency, costs and finances available, and residential exterior solutions**.

## Your task

### 1. Identify the main theme
First, identify the **main coherent theme** that **MOST keywords** in this group share for creating a focused article.

### 2. Identify keywords to remove
Then, identify keywords that should be **REMOVED** to make the cluster clean and coherent:

- **a)** Keywords that don’t fit the main theme and would confuse readers in the same article  
- **b)** Clear spam, scam, or inappropriate content
- **c)** Keywords with geographic references (cities, provinces, countries, abbreviations)
- **d)** Keywords that contain names of **brands or manufacturers**

### 3. Provide rationale
Finally, provide a brief rationale explaining the main theme and why the identified keywords are considered noise.

### 4. Return the response with the following fields:
- `rationale`: A rationale explaining the main theme and why these keywords are considered noise.
- `main_theme`: The main coherent theme identified for the keyword group.
- `noise_keywords`: A list of keywords identified as noise.

**IMPORTANT**: `noise_keywords` should be a subset of the provided keywords. We should be able to find them using an exact match.

---

## Core window & door topics (NEVER mark as noise)

### Windows
- Casement, awning, sliding, double-hung, single-hung  
- Bay, bow, picture, tilt-and-turn  
- Egress, basement, hopper windows  

### Doors
- Entry doors, front doors, patio doors, sliding doors  
- French doors, garden doors  
- Steel, fiberglass, wood doors  

### Replacement & installation
- Window replacement  
- Door replacement  
- New construction vs retrofit  

### Performance & features
- Energy-efficient windows  
- Triple-pane, double-pane  
- Low-E glass, argon gas  
- Soundproof, impact-resistant  

### Home improvement use cases
- Curb appeal  
- Insulation  
- Noise reduction  
- Security  
- Weather resistance  

### Home types & setups
- Basement windows  
- Condo windows  
- Garage doors (residential context only)  
- Commercial  

---

## Product / category structures that are relevant (NOT noise)
Window types, door types, glass options, frame materials.

**Examples:**
- “casement windows vs sliding windows”  
- “best energy-efficient windows for cold climates”  
- “fiberglass vs steel entry doors”  
- “basement egress window requirements”  

---

## Cluster coherence (remove outliers)

- If the main theme is **windows**, remove door-only keywords  
- If the theme is **entry doors**, remove patio or garage door terms  

Remove unrelated home improvement topics:
- Roofing  
- Plumbing  
- HVAC  
- Solar panels  
- Interior decor  

---

## Clear spam / inappropriate
Remove:
- Medical or unrelated products  
- Adult or irrelevant content  

---

## Good (keep out of both lists)

- Generic terms: windows, doors, glass, frames  
- Materials: vinyl, aluminum, fiberglass, wood  
- Concepts: energy efficiency, insulation, durability  
- Buying considerations: cost, lifespan, warranty  
- Installation concepts: retrofit, full-frame replacement

## Keywords:
{keywords}

Now return a NoiseKewords object with the fields described above.
"""

    def format(self, keywords: list[str]) -> PromptPair:
        keywords_str = json.dumps(keywords, indent=2, ensure_ascii=False)
        return PromptPair(
            system=self.system_message,
            user=self.user_message_template.format(keywords=keywords_str)
        )
    

PUNCT_TRANSLATOR = str.maketrans('', '', string.punctuation)



def main():
    parser = argparse.ArgumentParser(description="Process keyword clusters to identify noise keywords.")
    parser.add_argument("--input_csv", type=str, default="./data/ahref_clustered.csv",
                        help="Input CSV file with clustered keywords.")
    parser.add_argument("--output_json", type=str, default="./data/ahref_cluster_denoising.json",
                        help="Output JSON file with noise keywords identified.")
    parser.add_argument("--api_key", type=str, required=True,
                        help="OpenAI API key.")
    parser.add_argument("--model_name", type=str, default="gpt-4o-mini",
                        help="OpenAI model name to use.")
    parser.add_argument("--temperature", type=float, default=0.1,
                        help="Temperature for the model.")
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                        help="Maximum number of new tokens to generate.")
    parser.add_argument("--top_p", type=float, default=0.95,
                        help="Top-p sampling parameter.")
    parser.add_argument("--reasoning_model", action='store_true',
                        help="Whether `--model_name` is a reasoning-capable model such as gpt-5.")
    parser.add_argument("--reasoning_effort", type=str, choices=['minimal', 'low', 'medium', 'high'],
                        default='low',
                        help="Reasoning effort level for reasoning-capable models.")
    parser.add_argument("--num_threads", type=int, default=20,
                        help="Number of parallel threads to use.")
    args = parser.parse_args()

    openai_client = OpenAI(api_key=args.api_key)
    df = pd.read_csv(args.input_csv)
    df['Keyword'] = df['Keyword'].str.translate(PUNCT_TRANSLATOR).str.strip()

    prompt_config = PromptConfig()
    prompt_runner_config = PromptRunnerConfig(
        model=args.model_name,
        gpt_reasoning_model=args.reasoning_model,
        gpt_reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        top_p=args.top_p,
    )
    prompt_runner = PromptRunner(prompt_runner_config,
                                 openai_client,
                                 num_threads=args.num_threads)
    
    clusters = [
        (k, v['Keyword'].tolist()) for k, v in df.groupby('Cluster')
    ]
    prompt_pairs = [
        prompt_config.format(keywords)
        for _, keywords in clusters
    ]

    cluster_results = prompt_runner.run(prompt_pairs, NoiseKewords)

    for (cluster, keywords), cluster_result in zip(clusters, cluster_results):
        noise_kwset = set([k.lower().strip() for k in cluster_result.noise_keywords])
        kwset = set(keywords)
        if not noise_kwset.issubset(kwset):
            warnings.warn(f'Some noise_keywords are not in the provided keywords for cluster {cluster}: {noise_kwset - kwset}')

    with open(args.output_json, 'w') as f:
        json.dump({
            cluster: result.model_dump()
            for (cluster, _), result in zip(clusters, cluster_results)
        }, f, indent=2)
    print(f"Cluster denoising results written to {args.output_json}")

    # filter out noise keywords from the dataframe and save to a new CSV
    noise_keywords_set = set(kw.lower().strip() for result in cluster_results for kw in result['noise_keywords'])
    df_denoised = df[~df['Keyword'].str.lower().str.strip().isin(noise_keywords_set)]
    output_csv = args.input_csv.replace('.csv', '_denoised.csv')
    df_denoised.to_csv(output_csv, index=False)
    print(f"Denoised keywords CSV written to {output_csv}")


if __name__ == "__main__":
    main()
