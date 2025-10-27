"""
Generate knowledge base (KB) embeddings for KBLaM.

This script reads a dataset of knowledge triples or question–answer pairs
and computes dense vector embeddings for the key strings and values.
Embeddings are saved as ``.npy`` files in the specified output
directory.  Unlike the original implementation that called remote
services (e.g. OpenAI’s ada‐embeddings) or Azure, this version is
designed to run fully offline using sentence-transformers.  It
supports any encoder model available through the
``sentence_transformers`` library.  The default is
``all-MiniLM-L6-v2`` which provides a good trade‑off between quality
and speed.

The expected input is a JSON lines file produced by
``gen_synthetic_data.py``.  Each line should be a valid JSON object
containing at least the following fields:

* ``key_string`` – a natural language phrase used as the key (e.g.
  ``"the description of CompanyX"``).  If absent, the script
  attempts to construct it from ``description_type`` and ``name``.
* ``description`` – the value associated with the key (e.g. the
  description or objectives of the entity).

Usage example::

    python generate_kb_embeddings.py \
      --model_name all-MiniLM-L6-v2 \
      --dataset_path ./dataset_local/synthetic_data_QA.json \
      --dataset_name synthetic_data_QA \
      --output_path ./dataset_local

This will produce two files in ``dataset_local``::

    synthetic_data_QA_all-MiniLM-L6-v2_embd_key.npy
    synthetic_data_QA_all-MiniLM-L6-v2_embd_value.npy

You can adjust the model name to any encoder supported by
``sentence_transformers``.  Note that the model must fit in GPU
memory if ``--device cuda`` is selected; otherwise CPU will be used.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Iterable, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from kblam.utils.device_utils import get_device


def parser_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute knowledge base embeddings for KBLaM.  "
            "By default uses a local sentence-transformer model and "
            "expects a JSON lines dataset with key_string and description fields."
        )
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="all-MiniLM-L6-v2",
        help=(
            "Name of the sentence-transformers model to use for embedding "
            "(e.g. 'all-MiniLM-L6-v2', 'all-mpnet-base-v2').  Must be "
            "available locally or downloadable from HuggingFace."
        ),
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="synthetic_data",
        help="Label used when naming the output files.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help=(
            "Path to the input dataset file.  The file should contain "
            "one JSON object per line representing a DataPoint with at "
            "least 'key_string' and 'description' fields."
        ),
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset",
        help="Directory in which to save the output .npy files.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu", "npu", None],
        help="Device to run the embedding model on (cuda or cpu). If not set, auto-detected.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Number of sentences to encode in each batch.",
    )
    return parser.parse_args()


def read_dataset(path: str) -> List[dict]:
    """Read a JSON lines dataset into a list of dictionaries.

    Each non-empty line is parsed with ``json.loads``.  Lines that
    cannot be parsed are skipped with a warning.  The caller must
    ensure the resulting entries have the expected fields.

    Parameters
    ----------
    path : str
        Path to the input file.

    Returns
    -------
    list of dict
        Parsed dataset entries.
    """
    dataset: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                # Skip malformed lines
                print(f"[Warning] Skipping malformed JSON line {line_num}: {e}")
                continue
            dataset.append(obj)
    return dataset


def compute_embeddings(
    model: SentenceTransformer,
    sentences: Iterable[str],
    batch_size: int,
) -> np.ndarray:
    """Encode a sequence of sentences into a numpy array of embeddings.

    Parameters
    ----------
    model : SentenceTransformer
        Preloaded sentence-transformer model.
    sentences : iterable of str
        Strings to be encoded.  This iterable is consumed entirely.
    batch_size : int
        Number of sentences per encoding batch.

    Returns
    -------
    np.ndarray
        A 2D array of shape ``(len(sentences), embedding_dim)``.
    """
    # Collect sentences into list for batching
    sents = list(sentences)
    embeddings: List[np.ndarray] = []
    # Create batches
    for i in tqdm(range(0, len(sents), batch_size), desc="Encoding", unit="batch"):
        batch = sents[i : i + batch_size]
        # encode returns a numpy array when convert_to_numpy=True
        embd = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        embeddings.append(embd)
    # Concatenate results
    return np.vstack(embeddings) if embeddings else np.empty((0, model.get_sentence_embedding_dimension()))


def main() -> None:
    from kblam.utils.device_utils import get_device
    args = parser_args()
    # Load dataset entries
    dataset_entries = read_dataset(args.dataset_path)
    if not dataset_entries:
        raise ValueError(f"No valid entries were loaded from {args.dataset_path}")

    # Ensure output directory exists
    os.makedirs(args.output_path, exist_ok=True)

    # Load sentence-transformer model
    # Determine device for sentence-transformers: it accepts 'cuda' or 'cpu'
    # requested_device = args.device
    # if requested_device is None:
    #     detected = get_device()
    #     model_device = "cuda" if detected.type == "cuda" else "cpu"
    # else:
    #     model_device = requested_device
    detected = get_device()
    model_device = "npu" if getattr(detected, 'type', '') == 'npu' else ("cuda" if detected.type == "cuda" else "cpu")
    try:
        model = SentenceTransformer(args.model_name, device=model_device)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load sentence-transformer model '{args.model_name}' on device {model_device}.\n{e}"
        )

    # Build sequences for keys and values.  If key_string is missing,
    # fall back to constructing from description_type and name.
    key_texts: List[str] = []
    value_texts: List[str] = []
    for entry in dataset_entries:
        # Key
        key_text: Optional[str] = entry.get("key_string")
        if not key_text:
            desc_type = entry.get("description_type")
            name = entry.get("name")
            if desc_type and name:
                key_text = f"the {desc_type} of {name}"
            else:
                raise KeyError(
                    f"Entry missing 'key_string' and cannot construct one: {entry}"
                )
        key_texts.append(key_text)
        # Value
        value_text = entry.get("description")
        if value_text is None:
            raise KeyError(f"Entry missing 'description' field: {entry}")
        value_texts.append(value_text)

    # Compute embeddings
    print(f"Encoding {len(key_texts)} key strings using model '{args.model_name}'...")
    key_embeds = compute_embeddings(model, key_texts, args.batch_size)
    print(f"Encoding {len(value_texts)} value strings using model '{args.model_name}'...")
    value_embeds = compute_embeddings(model, value_texts, args.batch_size)

    # Sanity check
    assert key_embeds.shape[0] == len(key_texts)
    assert value_embeds.shape[0] == len(value_texts)

    # Determine save prefix
    save_prefix = f"{args.dataset_name}_{args.model_name}".replace("/", "-")
    key_save_path = os.path.join(args.output_path, f"{save_prefix}_embd_key.npy")
    val_save_path = os.path.join(args.output_path, f"{save_prefix}_embd_value.npy")

    # Save embeddings
    np.save(key_save_path, key_embeds)
    np.save(val_save_path, value_embeds)
    print(f"Saved key embeddings to {key_save_path}")
    print(f"Saved value embeddings to {val_save_path}")


if __name__ == "__main__":
    main()