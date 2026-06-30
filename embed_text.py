import torch
from transformers import AutoTokenizer, AutoModel, modeling_utils, AutoConfig
from collections import defaultdict
import os
import json
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
import torch.nn.functional as F

# Fix for missing ALL_PARALLEL_STYLES in modeling_utils
# This is a workaround for compatibility with older versions of transformers
# where ALL_PARALLEL_STYLES might not be defined.
# It ensures that the code runs without errors even if this attribute is missing.
# This is particularly useful for environments where the transformers library
# might not have the latest updates or features.
if (
    not hasattr(modeling_utils, "ALL_PARALLEL_STYLES")
    or modeling_utils.ALL_PARALLEL_STYLES is None
):
    modeling_utils.ALL_PARALLEL_STYLES = [
        "tp",
        "none",
        "colwise",
        "rowwise",
        "colwise_rep",
        "rowwise_rep",
    ]

def find_prompts_file(prompts_file: str, cache_dir: Optional[str] = None) -> str:
    """
    Search for the prompts file in multiple locations.
    
    Searches in the following order:
    1. The exact path provided (if it's an absolute path or exists as-is)
    2. Current working directory
    3. Cache directory (if provided)
    
    Args:
        prompts_file (str): The prompts file name or path
        cache_dir (Optional[str]): Additional directory to search in
        
    Returns:
        str: The full path to the found prompts file
        
    Raises:
        FileNotFoundError: If the prompts file cannot be found in any location
    """
    # List of directories to search
    search_paths = []
    
    # If it's already an absolute path or relative path that exists, try it first
    if os.path.exists(prompts_file):
        return os.path.abspath(prompts_file)
    
    # Add current working directory
    search_paths.append(os.getcwd())
    
    # Add cache directory if provided
    if cache_dir:
        search_paths.append(cache_dir)
    
    # Search in each directory
    for directory in search_paths:
        candidate = os.path.join(directory, prompts_file)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    
    # If not found, raise an error with helpful message
    searched_locations = "\n  - ".join(search_paths)
    raise FileNotFoundError(
        f"Prompts file '{prompts_file}' not found.\n"
        f"Searched in:\n  - {searched_locations}"
    )


def load_hf_llm(model_name) -> tuple:
    """
    Load a Hugging Face language model and its corresponding tokenizer.
    Args:
        model_name (str): The name or path of the Hugging Face model to load.
            This can be a model identifier from the Hugging Face Hub or a local path.
    Returns:
        tuple: A tuple containing:
            - tokenizer (AutoTokenizer): The loaded tokenizer with pad_token set to eos_token
            - model (AutoModel): The loaded Hugging Face model
    Note:
        The function sets the tokenizer's pad_token to the eos_token to ensure
        proper padding behavior during tokenization.
    """

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model



def embed_prompts(
    prompts: Iterable[str], hf_model: str, device: torch.device
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Embed a collection of text prompts using a HuggingFace language model.

    This function efficiently processes multiple prompts by grouping them by token length
    to enable batched processing, which improves performance compared to processing
    prompts individually.

    Args:
        prompts (Iterable[str]): An iterable of text prompts to embed.
        hf_model (str): The HuggingFace model identifier or path to use for embedding.
        device (torch.device): The device to run the model on.

    Returns:
        List[Tuple[Tensor, Tensor]]: A list of (embeddings, attention_mask) tuples,
            one per prompt. Embeddings have shape [L, hidden], masks have shape [L].
    """

    tokenizer, llm = load_hf_llm(hf_model)
    llm.to(device)

    # Tokenize all prompts without padding
    tokenized_prompts = []
    embedded_tuples = []

    for prompt in prompts:
        tokenized_prompts.append(
            tokenizer(prompt, padding=False, return_tensors="pt", truncation=False)
        )

    # Split the tokenized tensors by length
    length_groups = defaultdict(list)
    for item in tokenized_prompts:
        length = item["input_ids"].shape[1]
        length_groups[length].append(item)

    # Embed each group as a batch
    for group in length_groups.values():
        input_ids = torch.cat([item["input_ids"] for item in group], dim=0).to(
            llm.device
        )
        attention_mask = torch.cat(
            [item["attention_mask"] for item in group], dim=0
        ).to(llm.device)

        outputs = llm(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state.detach().cpu()
        masks = attention_mask.detach().cpu()
        for emb, mask in zip(embeddings, masks):
            embedded_tuples.append((emb, mask))

    del tokenizer, llm  # Free memory
    torch.cuda.empty_cache()
    return embedded_tuples


def pool_embeddings(
    embedded_tuples: List[Tuple[torch.Tensor, torch.Tensor]],
    strategy: str = "mean",
) -> List[torch.Tensor]:
    """Pool token-level embeddings to sentence-level using the given strategy.

    Args:
        embedded_tuples: List of (embeddings [L, hidden], attention_mask [L]) tuples.
        strategy: Pooling strategy - "mean" for masked mean pooling, "cls" for first token.

    Returns:
        List of pooled tensors, each with shape [hidden].
    """
    pooled = []
    for emb, mask in embedded_tuples:
        if strategy == "cls":
            pooled.append(emb[0])
        elif strategy == "mean":
            mask_expanded = mask.unsqueeze(-1).float()  # [L, 1]
            pooled.append((emb * mask_expanded).sum(dim=0) / mask_expanded.sum(dim=0).clamp(min=1e-9))
        else:
            raise ValueError(f"Unknown pooling strategy: {strategy}")
    return pooled


def normalize_embeddings(tensors: List[torch.Tensor]) -> List[torch.Tensor]:
    """L2-normalize each tensor along the last dimension."""
    return [F.normalize(t, p=2, dim=-1) for t in tensors]



def get_cache_filename(
    prompts_file: str,
    model_name: str,
    sentence_embedding: bool = False,
    pooling_strategy: str = "mean",
    normalize: bool = False,
) -> str:
    """
    Generate a cache filename based on the prompts file, model, and embedding options.

    Args:
        prompts_file (str): Path to the prompts JSON file
        model_name (str): Name of the HuggingFace model (may contain slashes)
        sentence_embedding (bool): If True, include pooling strategy in filename.
        pooling_strategy (str): Pooling strategy used (mean, cls).
        normalize (bool): If True, append '_norm' to filename.

    Returns:
        str: A sanitized filename for the cached embeddings
    """
    prompts_basename = Path(prompts_file).stem
    model_basename = model_name.replace('/', '_')

    if sentence_embedding:
        suffix = f"_{pooling_strategy}"
        if normalize:
            suffix += "_norm"
    else:
        suffix = ""

    cache_filename = f"{prompts_basename}_{model_basename}{suffix}_embeddings.pt"
    return cache_filename


def should_reembed(prompts_file: str, cache_file: str) -> bool:
    """
    Check if embeddings should be regenerated by comparing file modification times.
    
    Args:
        prompts_file (str): Path to the prompts JSON file
        cache_file (str): Path to the cached embeddings file
        
    Returns:
        bool: True if embeddings should be regenerated, False if cache is fresh
    """
    # If cache doesn't exist, need to embed
    if not os.path.exists(cache_file):
        return True
    
    # If prompts file doesn't exist, something is wrong
    if not os.path.exists(prompts_file):
        raise FileNotFoundError(f"Prompts file not found: {prompts_file}")
    
    # Compare modification times
    prompts_mtime = os.path.getmtime(prompts_file)
    cache_mtime = os.path.getmtime(cache_file)
    
    # Need to re-embed if prompts file is newer than cache
    return prompts_mtime > cache_mtime


def load_or_embed_prompts(
    prompts_file: str,
    hf_model: str,
    device: torch.device,
    cache_dir: Optional[str] = None,
    sentence_embedding: bool = False,
    pooling_strategy: str = "mean",
    normalize: bool = False,
) -> List[torch.Tensor]:
    """
    Load cached embeddings or generate new ones if cache is invalid or missing.

    Args:
        prompts_file (str): Path or filename of the prompts JSON file
        hf_model (str): The HuggingFace model identifier to use for embedding
        device (torch.device): The device to run the model on
        cache_dir (Optional[str]): Directory to store/load cached embeddings.
                                   If None, caching is disabled.
        sentence_embedding (bool): If True, pool token embeddings to produce
                                   a single vector per prompt.
        pooling_strategy (str): Pooling strategy for sentence embeddings: "mean" or "cls".
        normalize (bool): If True, L2-normalize sentence embeddings.

    Returns:
        List[torch.Tensor]: List of embedded tensors, one for each prompt.
            Token-level: each tensor has shape [L, hidden_size].
            Sentence-level: each tensor has shape [hidden_size].
    """

    # Find the prompts file in available locations
    prompts_path = find_prompts_file(prompts_file, cache_dir)
    print(f"Found prompts file at: {prompts_path}")

    # Load prompts from file (only once)
    with open(prompts_path, 'r') as f:
        prompts = json.load(f)

    def _process(embedded_tuples):
        if sentence_embedding:
            result = pool_embeddings(embedded_tuples, strategy=pooling_strategy)
            if normalize:
                result = normalize_embeddings(result)
            return result
        else:
            return [emb for emb, _ in embedded_tuples]

    # If no cache directory specified, always embed
    if cache_dir is None:
        print(f"No cache directory specified, embedding prompts")
        return _process(embed_prompts(prompts, hf_model, device))

    # Create cache directory if it doesn't exist
    os.makedirs(cache_dir, exist_ok=True)

    # Generate cache filename (sentence embeddings get a different cache file)
    cache_filename = get_cache_filename(
        prompts_path, hf_model, sentence_embedding, pooling_strategy, normalize
    )
    cache_path = os.path.join(cache_dir, cache_filename)

    # Check if we need to re-embed
    if should_reembed(prompts_path, cache_path):
        print(f"Cache miss or stale cache for {prompts_path} with model {hf_model}")
        print(f"Embedding prompts and saving to {cache_path}")

        embedded_tensors = _process(embed_prompts(prompts, hf_model, device))

        torch.save(embedded_tensors, cache_path)
        print(f"Saved embedded prompts to cache: {cache_path}")

        return embedded_tensors
    else:
        print(f"Loading cached embeddings from {cache_path}")
        embedded_tensors = torch.load(cache_path, weights_only=False)
        return embedded_tensors