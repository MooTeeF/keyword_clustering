import argparse
from collections import OrderedDict
from dataclasses import dataclass
import json
from typing import Literal
import warnings

from openai import OpenAI
import pandas as pd
from pydantic import BaseModel

from prompt_runner import BasePromptConfig, PromptPair, PromptRunner, PromptRunnerConfig


class BlogTopic(BaseModel):
    title: str
    """A blog-friendly title"""
    description: str
    """At least 160 characters"""


class BlogTopicResult(BaseModel):
    rationale: str
    """A rationale explaining the reasoning behind the decisions made for the blog topic"""
    cluster_label: str
    """Provide a concise, niche name for this group of keywords (not too broad)."""
    good_for_blog: Literal['YES', 'NO']
    """- `"Yes"` if the cluster is relevant for **window and door blog content**  
- `"No"` if the cluster is irrelevant, scammy, or purely branded competitor queries"""
    needs_review: Literal['YES', 'NO']
    """`"Yes"` or `"No"` to flag if the cluster might need human review."""
    suggested_blogs: list[BlogTopic]
    """Exactly **3 blog-friendly titles** for **window and door homeowners / renovators**, along with **descriptions, at least 160 characters each**"""
    noise_keywords: list[str]
    """List any keywords that seem irrelevant or off-topic. Only flag obvious outliers."""


@dataclass
class PromptConfig(BasePromptConfig):

    system_message: str = """You are an experienced SEO and content strategist for a window and door company. 

The audience is homeowners, renovators, and property buyers in canada who want to avoid expensive mistakes. They care about drafts, noise, energy bills, aging windows, security, renovation budgets, and constraints like condos or basements."""

    user_message_template: str = """You are analyzing keyword clusters for a content strategy project focused on **windows, doors, window and door replacement, buying guides, exterior inspiration, installation services, materials, styles, energy efficiency, and residential exterior solutions**. The goal is to decide whether a keyword cluster is good for creating blog content that educates **homeowners, renovators, and property buyers** about choosing the right windows and doors, understanding performance and material differences, planning replacements, and improving comfort, efficiency, and curb appeal. These blogs should connect real homeowner challenges (such as energy loss, noise, drafts, aging windows, security concerns, renovation budgets, condo or basement constraints) with **practical window and door solutions, product guidance, and installation considerations**.

## You must return a BlogTopicResult object with the following fields

- **"rationale"**
  Provide a rationale explaining the following:
  - why the cluster is or isin't good for content.
  - why it needs review or not.
  - the reasoning behind picking the cluster label and suggested blogs

- **"cluster_label"**  
  Provide a concise, niche name for this group of keywords (not too broad).

- **"good_for_blog"**  
  - `"Yes"` if the cluster is relevant for **window and door blog content**  
  - `"No"` if the cluster is irrelevant, scammy, or purely branded competitor queries  

- **"needs_review"**  
  `"Yes"` or `"No"` to flag if the cluster might need human review.

- **"suggested_blogs"**  
  Exactly **3 blog suggestions** for **window and door homeowners / renovators**, with the following fields:
  - **"title"**: a blog-friendly title
  - **"description"**: at least 160 characters

- **"noise_keywords"**  
  List any keywords that seem irrelevant or off-topic. Only flag obvious outliers.
---

Here is the list of keywords:
{keywords}

Now return a BlogTopicResult object
"""

    def format(self, keywords: list[str]) -> PromptPair:
        keywords_str = json.dumps(keywords, indent=2, ensure_ascii=False)
        return PromptPair(
            system=self.system_message,
            user=self.user_message_template.format(keywords=keywords_str)
        )


def main():
    parser = argparse.ArgumentParser(description="Process keyword clusters to identify noise keywords.")
    parser.add_argument("--input_csv", type=str, default="./data/ahref_clustered_denoised.csv",
                        help="Input CSV file with clustered and denoised keywords.")
    parser.add_argument("--output_json", type=str, default="./data/ahref_blog_topic_generation.json",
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
    parser.add_argument("--min_cluster_volume", type=int, default=0,
                        help="Minimum total cluster volume to process.")
    parser.add_argument('--min_cluster_size', type=int, default=1,
                        help="Minimum cluster size to process.")
    parser.add_argument("--num_threads", type=int, default=20,
                        help="Number of parallel threads to use.")
    args = parser.parse_args()

    openai_client = OpenAI(api_key=args.api_key)
    df = pd.read_csv(args.input_csv)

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

    results = prompt_runner.run(prompt_pairs, BlogTopicResult)

    for (cluster, keywords), result in zip(clusters, results):
        noise_kwset = set([k.lower().strip() for k in result.noise_keywords])
        kwset = set(keywords)
        if not noise_kwset.issubset(kwset):
            warnings.warn(f'Some noise_keywords are not in the provided keywords for cluster {cluster}: {noise_kwset - kwset}')

    # filter out noise keywords from the dataframe and save to a new CSV
    noise_keywords_set = set(kw.lower().strip() for result in results for kw in result.noise_keywords)
    df_denoised = df[~df['Keyword'].str.lower().str.strip().isin(noise_keywords_set)]

    # calculate cluster metrics (search volume / cluster size) to filter small / low volume clusters
    cluster_metrics = df_denoised.groupby('Cluster').agg(
        total_volume=pd.NamedAgg(column='Volume', aggfunc='sum'),
        cluster_size=pd.NamedAgg(column='Keyword', aggfunc='count'),
    ).reset_index()
    valid_clusters = cluster_metrics[
        (cluster_metrics['total_volume'] >= args.min_cluster_volume) &
        (cluster_metrics['cluster_size'] >= args.min_cluster_size)
    ]['Cluster'].tolist()
    df_denoised = df_denoised[df_denoised['Cluster'].isin(valid_clusters)]

    # sort clusters by total volume descending
    cluster_volume_map = cluster_metrics.set_index('Cluster')['total_volume'].to_dict()
    sorted_clusters = sorted(
        [cluster for cluster, _ in clusters],
        key=lambda c: cluster_volume_map.get(c, 0),
        reverse=True,
    )
    results_by_cluster = {
        cluster: result.model_dump()
        for (cluster, _), result in zip(clusters, results)
    }
    with open(args.output_json, 'w') as f:
        json.dump(OrderedDict({
            cluster: {
                **results_by_cluster[cluster],
                'total_volume': cluster_volume_map.get(cluster, 0)
            }
            for cluster in sorted_clusters
        }), f, indent=2)
    print(f"Blog topic generation results written to {args.output_json}")

    output_csv = args.input_csv.replace('.csv', '_further_denoised.csv')
    df_denoised.to_csv(output_csv, index=False)
    print(f"Further-denoised keywords written to {output_csv}")


if __name__ == "__main__":
    main()
