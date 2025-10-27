"""
Synthetic data generation for KBLaM using a local Ollama model.

This script produces synthetic knowledge-base triples and question–answer pairs
for instruction tuning.  It replaces the original Azure OpenAI dependency
with a local language model served by Ollama.  You can specify the model
via ``--model_name`` (e.g. ``qwen3:8b``) and the Ollama endpoint via
``--endpoint_url``.  The default endpoint is ``http://localhost:11434``.

The generated dataset has three stages:

1. **Raw entities** – random names, descriptions, objectives and purposes
   constructed from a mixture of seed idea sources and data types.  These
   are stored in the file given by ``--raw_output_file``.
2. **QA pairs** – each entity is converted into three
   ``DataPoint`` objects (for ``description``, ``objectives`` and
   ``purpose``), each with a question ``Q``, an answer ``A`` and a
   ``key_string``.  These are saved to ``--output_file``.
3. **Augmented and perturbed QA** – optional perturbation of names in
   questions and generation of extended open-ended questions and answers.
   The perturbed questions are saved to ``--perturbed_output_file`` and
   the augmented QA pairs to ``--augmented_output_file``.

Usage example:

.. code:: bash

   conda activate kblam
   python gen_synthetic_data.py \
     --model_name qwen3:8b \
     --endpoint_url http://localhost:11434 \
     --output_path ./dataset_local \
     --generate_related_people

This will create the directory ``dataset_local`` containing the JSONL
files specified by the command‑line arguments.

Note that this script does *not* compute sentence embeddings; it relies
on the training pipeline to use OpenAI’s ada‑002 model or another
sentence encoder for that purpose.
"""

import argparse
import json
import os
import re
import sys
import queue
import atexit
import time as _time
import datetime
from itertools import product
from typing import Tuple, List, Optional, Any

from tqdm import tqdm

# Import LocalGPT instead of the Azure GPT client.  LocalGPT
# communicates with an Ollama instance running on localhost by default.
from kblam.gpt_session import LocalGPT
from kblam.utils.data_utils import DataPoint, Entity, save_entity

import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler

# Centralized logging bootstrap; concrete handlers are configured in main() via setup_logging.
def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p

# Reduce Transformers log noise (env + API). Keep harmless if transformers not present.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
try:
    from transformers import logging as hf_logging  # type: ignore
    hf_logging.set_verbosity_error()
except Exception:
    pass

def setup_logging(base_logs_dir: str, run_id: str, shard_name: Optional[str] = None, tee_console: bool = True):
    """Setup rotating text logs and return (logger_adapter, files_dict).

    - base_logs_dir: KBLaM/logs/dataset_generation_logs
    - run_id: e.g. 2025-08-25T15-40-06_llama31
    - shard_name: e.g. shard-0
    """
    run_dir = _ensure_dir(os.path.join(base_logs_dir, run_id))
    logs_dir = _ensure_dir(os.path.join(run_dir, "logs"))

    # Update latest symlink if possible
    latest_link = os.path.join(base_logs_dir, "latest")
    try:
        if os.path.islink(latest_link) or os.path.exists(latest_link):
            os.remove(latest_link)
        os.symlink(run_dir, latest_link)
    except Exception:
        pass

    # Reset root handlers
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)

    log_queue: queue.Queue = queue.Queue(-1)
    qh = QueueHandler(log_queue)
    root.addHandler(qh)

    # Rotating run.log
    run_handler = RotatingFileHandler(
        os.path.join(logs_dir, "run.log"), maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    run_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] [%(processName)s:%(threadName)s] %(message)s")
    )

    handlers = [run_handler]

    # Shard-specific log file with filter
    if shard_name:
        shard_handler = RotatingFileHandler(
            os.path.join(logs_dir, f"{shard_name}.log"), maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        shard_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

        class _ShardFilter(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                return getattr(record, "shard", None) == shard_name

        shard_handler.addFilter(_ShardFilter())
        handlers.append(shard_handler)

    if tee_console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        handlers.append(ch)

    listener = QueueListener(log_queue, *handlers, respect_handler_level=True)
    listener.start()
    atexit.register(listener.stop)

    logger = logging.LoggerAdapter(logging.getLogger("kblam.dataset_gen"), {"shard": shard_name})

    files = {
        "run_dir": run_dir,
        "progress": os.path.join(run_dir, "progress.jsonl"),
        "errors": os.path.join(run_dir, "errors.jsonl"),
        "heartbeat": os.path.join(run_dir, "heartbeat.jsonl"),
        "cfg": os.path.join(run_dir, "cfg.json"),
    }
    return logger, files

def append_jsonl(path: str, obj: dict) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def construct_prompts(entity: DataPoint) -> Tuple[str, str, str]:
    """Construct a question, answer and key string from a data point.

    Each ``DataPoint`` stores a ``name``, ``description_type`` (one of
    ``"description"``, ``"objectives"`` or ``"purpose"``) and
    ``description`` (the text of the description).  This function
    generates a natural language question and answer pair and a key
    string used for key/value embeddings.

    Parameters
    ----------
    entity : DataPoint
    The input data point containing the name, description type and
    description value.

    Returns
    -------
    tuple[str, str, str]
    A tuple ``(Q, A, key_string)`` where ``Q`` is the question,
    ``A`` is the answer and ``key_string`` is the phrase
    ``"the {description_type} of {name}"`` used in knowledge
    embedding.
    """
    Q = f"What is the {entity.description_type} of {entity.name}?"
    A = f"The {entity.description_type} of {entity.name} is {entity.description}."
    key_string = f"the {entity.description_type} of {entity.name}"
    return Q, A, key_string


class SyntheticDataGenerator(LocalGPT):
    """Generate synthetic entities and QA pairs using a local LLM.

    This class inherits from :class:`LocalGPT` and thus uses a local
    model served by Ollama to generate entity names, descriptions and
    related data.  It defines a system prompt and additional
    templates to structure the generation.
    """

    def __init__(
        self,
        model_name: str,
        endpoint_url: str = "http://localhost:11434",
        max_per_data_type: Optional[int] = None,
        **kwargs,
    ) -> None:
        # System prompt for entity generation
        self.system_prompt = """You are a AI system that generates synthetic data examples in JSON format."""

        # JSON schema for generated entities
        # Explicitly instruct the model to return exactly one JSON
        # object and to avoid arrays or bullet lists.  Some models
        # (e.g. gemma3:4b) have a tendency to return lists or
        # multiple objects; emphasising the required format helps
        # mitigate that behaviour.
        self.entity_format_prompt = """
            \nMake sure to generate a single data point in the following JSON format and nothing else:
            {
                "name": "{name}",
                "description": "{description}",
                "objectives": "{objectives}",
                "purpose": "{purpose}"
            }
            Do not output any lists, arrays, multiple objects, or additional commentary.
        """

        # Second‑phase prompt: generate description, objectives and purpose
        self.prompt_2nd_phase = (
            """
            Now for each of the names generated, generate a short description, short objectives, and a purpose for the data point.
            Please ensure that the generated contents has **LOW** correlation with the name.
            Make the data point styles diverse using a mixture of formal and informal language.
        """
            + self.entity_format_prompt
            + " Do **NOT** generate anything else."
        )

        # Categories to seed name generation.  ``idea_sources``
        # represents subjects to innovate around and ``data_types``
        # describes the kind of entity (e.g. person name, project, company).
        self.idea_sources = [
            "software companies",
            "tech companies",
            "software tools",
            "greek letters",
            "product reviews",
            "product releases",
            "work-related concepts",
            "work-related documents",
            "document types",
            "financial terms",
            "legal terms",
            "medical terms",
            "fiction characters",
            "famous rock bands",
            "birds",
            "animals",
            "natural phenomena",
            "physical locations",
            "artist names",
            "classical music",
            "musical instruments",
            "music genres",
            "art styles",
            "ancient Roman concepts",
            "Hindu myths",
            "Cthulhu Mythos",
            "real-world company names",
            "mythological creatures",
            "planets and stars",
            "historical figures",
            "political figures",
            "literary genres",
            "botanical names",
            "famous landmarks",
            "scientific concepts",
            "space missions",
            "inventions",
            "philosophical terms",
            "chemical elements",
            "famous scientists",
            "famous mathematicians",
            "famous authors",
            "marine life",
            "mythological places",
            "famous battles",
            "sports teams",
            "sport events",
            "food and drinks",
        ]

        self.data_types = [
            "person name",
            "idea",
            "team",
            "meeting",
            "event",
            "location",
            "document",
            "presentation",
            "meeting",
            "conference",
            "workshop",
            "database",
            "organization",
            "tech company",
            "car company",
            "entertainment company",
            "construction company",
            "retail company",
            "finance company",
            "healthcare company",
            "restaurant",
            "hotel",
            "museum",
            "university",
            "educational institution",
            "government agency",
            "hospital",
            "github repo",
            "project",
            "meeting room",
            "building",
            "product",
            "lab",
            "airline",
            "textbook",
            "tv show",
            "music album",
            "website",
            "personal blog",
            "gaming company",
            "game",
            "movie studio",
            "consulting firm",
            "biotech company",
            "app",
            "software tool",
            "bookstore",
            "coffee shop",
            "bar",
            "e-commerce site",
            "social media platform",
            "fitness brand",
            "fashion brand",
            "beauty brand",
            "food brand",
            "drink brand",
            "sports brand",
            "travel brand",
            "non-profit organization",
            "political party",
        ]

        # Optional limit for number of generated instructions per data_type.
        # When set to an integer, get_instructions will generate at most this
        # many (idea_source, data_type) combinations per data_type.  This
        # allows easy scaling up/down of the dataset size while keeping the
        # underlying lists intact.
        self.max_per_data_type: Optional[int] = max_per_data_type

        # Initialise the LocalGPT client with the provided model and endpoint
        super().__init__(model_name=model_name, endpoint_url=endpoint_url, **kwargs)
        # Verify connectivity to the local model by issuing a simple test query.
        # If the model responds, print a success message to stdout.
        try:
            test_messages = [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "ping"},
            ]
            response = self.api_call_chat(test_messages)
            # If we get any response, consider the connection successful.
            if response:
                print(f"Successfully connected to local model '{model_name}' at {endpoint_url}")
                logging.info(
                    "Successfully connected to local model '%s' at %s", model_name, endpoint_url
                )
        except Exception:
            # Log and rethrow to indicate failure to connect at initialisation.
            logging.exception(
                "Failed to connect to local model '%s' at %s during initialisation", model_name, endpoint_url
            )
            raise

    def get_instructions(self) -> List[str]:
        """Create a list of instructions for generating seed names.

        Each instruction asks the model to generate a name of type
        ``name_type`` influenced by an ``idea_type``.  By default, we
        iterate over the Cartesian product of ``idea_sources`` and
        ``data_types``.  When ``self.max_per_data_type`` is set to a
        positive integer, we restrict the number of combinations per
        data type to that many, taking the first ``max_per_data_type``
        elements of ``idea_sources`` for each ``data_type``.  This
        enables easy scaling of dataset size for experimentation.
        """
        instructions: List[str] = []
        if self.max_per_data_type is None or self.max_per_data_type <= 0:
            # Full Cartesian product
            for name_type, idea_type in product(self.idea_sources, self.data_types):
                instructions.append(
                    f"Please randomly generate a {name_type} name innovated by or associated with {idea_type}."
                    "The generated name should be of diverse style and length. A valid name should consist of a single word (such as Alexandria or Microsoft) or multiple words (such as Microsoft Office or Theta-Phoenix Entertainment). "
                )
        else:
            # Restricted number per data_type
            k = int(self.max_per_data_type)
            # Use a slice of idea_sources; if fewer than k idea_sources, use all
            limited_sources = self.idea_sources[:k]
            for idea_type in self.data_types:
                for name_type in limited_sources:
                    instructions.append(
                        f"Please randomly generate a {name_type} name innovated by or associated with {idea_type}."
                        "The generated name should be of diverse style and length. A valid name should consist of a single word (such as Alexandria or Microsoft) or multiple words (such as Microsoft Office or Theta-Phoenix Entertainment). "
                    )
        return instructions

        
    def generate_entity(self, instruction: str) -> Optional[Entity]:
        """Generate a single entity (name + description/objectives/purpose).

        Phase 1: generate a name
        Phase 2: generate {name, description, objectives, purpose} as ONE JSON object
        """
        # ---------------- Phase 1: name ----------------
        prompt = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": instruction},
        ]
        gpt_name = self.api_call_chat(prompt)

        # ---------------- Phase 2: full JSON ----------------
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": gpt_name or ""},
            {"role": "user", "content": self.prompt_2nd_phase},
        ]
        gpt_output = self.api_call_chat(messages)

        # ---- helper: extract first {...} JSON, stripping <think> / code fences
        def _extract_first_json(text: Optional[str]) -> Optional[str]:
            if not text:
                return None
            # strip <think>...</think> or any <tag>...</tag>
            cleaned = re.sub(r"<[^>]+>.*?</[^>]+>", "", text, flags=re.DOTALL)
            # strip ```json ... ``` or ``` ... ```
            cleaned = re.sub(r"```(?:json)?(.*?)```", r"\1", cleaned, flags=re.DOTALL)
            cleaned = cleaned.strip()
            # first {...}
            m = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
            return m.group(0) if m else None

        json_str = _extract_first_json(gpt_output)

        # ---- hard retry once if not found
        if not json_str:
            strict_prompt = (
                self.entity_format_prompt
                + "\nONLY output ONE JSON object. "
                "No <think>, no commentary, no list/array, no extra text. "
                "Begin with '{' and end with '}'."
            )
            retry_messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": gpt_output or ""},
                {"role": "user", "content": strict_prompt},
            ]
            gpt_output2 = self.api_call_chat(retry_messages)
            json_str = _extract_first_json(gpt_output2)

        if not json_str:
            logging.error(
                "Empty or non‑JSON response when generating entity. Raw:\n%s", gpt_output
            )
            print("[Warning] Model did not return a JSON object; skipping this instruction.")
            raise ValueError("Model returned empty/non‑JSON response")

        # ---- parse JSON with sanitization + array-to-first-obj fallback
        entity_data: Any = None
        try:
            entity_data = json.loads(json_str)
        except json.JSONDecodeError:
            # remove invisible control chars and retry
            sanitized = "".join(ch for ch in json_str if ch >= " " or ch in "\t\n\r")
            try:
                entity_data = json.loads(sanitized)
            except Exception as e:
                logging.error("Invalid JSON after sanitize. Raw JSON snippet:\n%s", json_str)
                print("[Error] Received invalid JSON from model; see log for details.")
                raise e

        # if it's a list, take the first dict
        if isinstance(entity_data, list):
            if entity_data and isinstance(entity_data[0], dict):
                entity_data = entity_data[0]
            else:
                logging.error("Unexpected JSON structure (list w/o dict head): %s", entity_data)
                print("[Error] Unexpected JSON structure; see log for details.")
                raise ValueError("Unexpected JSON structure")

        if not isinstance(entity_data, dict):
            logging.error("Unexpected JSON structure (not dict): %s", entity_data)
            print("[Error] Unexpected JSON structure; see log for details.")
            raise ValueError("Unexpected JSON structure")

        # ---- build Entity
        try:
            entity = Entity(**entity_data)
            return entity
        except Exception:
            logging.exception("Failed to construct Entity from parsed data: %s", entity_data)
            print("[Warning] Failed to construct Entity; skipping this entity.")
            return None

    # def generate_entity(self, instruction: str) -> Optional[Entity]:
    #     """Generate a single entity (name + description/objectives/purpose).

    #     The generation occurs in two phases: first a name is generated
    #     using the provided ``instruction``; second, descriptions are
    #     generated conditioned on that name using ``self.prompt_2nd_phase``.
    #     """
    #     # Phase 1: generate a name
    #     prompt = [
    #         {"role": "system", "content": self.system_prompt},
    #         {"role": "user", "content": instruction},
    #     ]
    #     gpt_output = self.api_call_chat(prompt)

    #     # Phase 2: generate description, objectives and purpose
    #     messages = [
    #         {"role": "system", "content": self.system_prompt},
    #         {"role": "user", "content": instruction},
    #         {"role": "assistant", "content": gpt_output},
    #         {"role": "user", "content": self.prompt_2nd_phase},
    #     ]
    #     gpt_output = self.api_call_chat(messages)

    #     # Ensure we received a response from the model
    #     if not gpt_output:
    #         logging.error(
    #             "Empty response when generating entity for instruction: %s", instruction
    #         )
    #         print("[Warning] Empty response from model; skipping this entity instruction.")
    #         raise ValueError("Model returned empty response during entity generation")
    #     # The model may return additional commentary, `<think>` tags or
    #     # Markdown code fences.  First remove any HTML‑like tags (e.g.
    #     # <think>...</think>) then attempt to extract a JSON array or
    #     # object from the remaining text.
    #     cleaned = re.sub(r"<[^>]+>.*?</[^>]+>", "", gpt_output, flags=re.DOTALL).strip()
    #     # Attempt to capture either a JSON array ( [...] ) or a JSON object ( {...} ).
    #     json_str = ""
    #     array_match = re.search(r"\[.*?\]", cleaned, flags=re.DOTALL)
    #     obj_match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    #     if array_match:
    #         # If an array is present, extract the entire bracketed string
    #         json_str = array_match.group(0)
    #     elif obj_match:
    #         # Fallback to the first object found
    #         json_str = obj_match.group(0)
    #     else:
    #         # If no braces found, use the entire cleaned string
    #         json_str = cleaned
    #     # Parse the JSON output into an Entity.  We try several
    #     # strategies to salvage the JSON in case the model includes
    #     # invalid characters or returns an array of objects.  If all
    #     # attempts fail, we log the offending output and re‑raise.
    #     entity_data: Any = None
    #     try:
    #         entity_data = json.loads(json_str)
    #     except json.JSONDecodeError as e:
    #         # If the string is a JSON array, parse and take the first element
    #         stripped = json_str.strip()
    #         if stripped.startswith("[") and stripped.endswith("]"):
    #             try:
    #                 arr = json.loads(stripped)
    #                 if isinstance(arr, list) and arr:
    #                     entity_data = arr[0]
    #             except Exception:
    #                 entity_data = None
    #         # Remove any non‑printable control characters and try again
    #         if entity_data is None:
    #             sanitized = "".join(
    #                 ch for ch in json_str if ch >= " " or ch in "\t\n\r"
    #             )
    #             try:
    #                 entity_data = json.loads(sanitized)
    #             except Exception:
    #                 entity_data = None
    #         # If still None, log and inform user
    #         if entity_data is None:
    #             logging.error(
    #                 "Invalid JSON returned by model when generating entity. Raw output: %s", gpt_output
    #             )
    #             print(
    #                 "[Error] Received invalid JSON from model when generating entity; see log for details."
    #             )
    #             raise e
    #     # If we parsed a list at the top level, take the first element
    #     if isinstance(entity_data, list):
    #         if entity_data and isinstance(entity_data[0], dict):
    #             entity_data = entity_data[0]
    #         else:
    #             logging.error(
    #                 "Unexpected JSON structure when generating entity: %s", entity_data
    #             )
    #             print(
    #                 "[Error] Received unexpected JSON structure when generating entity; see log for details."
    #             )
    #             raise ValueError("Unexpected JSON structure")
    #     if not isinstance(entity_data, dict):
    #         logging.error(
    #             "Unexpected JSON structure when generating entity: %s", entity_data
    #         )
    #         print(
    #             "[Error] Received unexpected JSON structure when generating entity; see log for details."
    #         )
    #         raise ValueError("Unexpected JSON structure")
    #     # If entity_data is a list whose first element is a dict, use the first element
    #     if isinstance(entity_data, list):
    #         # We expect a list of candidate objects.  If the first element is a
    #         # dictionary, use it.  Otherwise we cannot salvage a valid entity.
    #         if entity_data and isinstance(entity_data[0], dict):
    #             entity_data = entity_data[0]
    #         else:
    #             # Unexpected structure (e.g. list of strings).  Log and skip
    #             logging.error(
    #                 "Unexpected JSON structure when generating entity: %s", entity_data
    #             )
    #             print(
    #                 "[Warning] Received unexpected JSON structure when generating entity; skipping."
    #             )
    #             return None
    #     # If after salvage we still don't have a dict, skip this entity
    #     if not isinstance(entity_data, dict):
    #         logging.error(
    #             "Unexpected JSON structure when generating entity: %s", entity_data
    #         )
    #         print(
    #             "[Warning] Received unexpected JSON structure when generating entity; skipping."
    #         )
    #         return None
    #     try:
    #         entity = Entity(**entity_data)
    #         return entity
    #     except Exception:
    #         # If constructing the Entity fails, log and skip
    #         logging.exception(
    #             "Failed to construct Entity from data when generating entity: %s", entity_data
    #         )
    #         print(
    #             "[Warning] Failed to construct Entity from data; skipping this entity."
    #         )
    #         return None

    def generate_related_data(self, entity: Entity) -> Optional[Entity]:
        """Generate a related person name for a given entity.

        The generated person should be associated with the entity (e.g.
        an employee, a character in a book).  We reuse the same JSON
        format as in entity generation.
        """
        instruction = (
            f"Generate a person name related to the entity {entity.name} with description {entity.description}."
            "The person needs to be associated with the entity in some way. e.g. they work in the company or they are a character in the book."
            f"Make sure the entity is in the format of {self.entity_format_prompt}"
        )

        prompt = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": instruction},
        ]

        gpt_output = self.api_call_chat(prompt)
        # Ensure non-empty response
        if not gpt_output:
            logging.error(
                "Empty response when generating related data for entity '%s'", entity.name
            )
            print(
                f"[Warning] Empty response when generating related data for entity '{entity.name}'; skipping."
            )
            raise ValueError("Model returned empty response during related data generation")
        # Clean and extract JSON if the model returns additional commentary
        cleaned = re.sub(r"<[^>]+>.*?</[^>]+>", "", gpt_output, flags=re.DOTALL).strip()
        # Attempt to capture either a JSON array or single object
        json_str = ""
        array_match = re.search(r"\[.*?\]", cleaned, flags=re.DOTALL)
        obj_match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
        if array_match:
            json_str = array_match.group(0)
        elif obj_match:
            json_str = obj_match.group(0)
        else:
            json_str = cleaned
        entity_data: Any = None
        try:
            entity_data = json.loads(json_str)
        except json.JSONDecodeError as e:
            stripped = json_str.strip()
            # handle array
            if stripped.startswith("[") and stripped.endswith("]"):
                try:
                    arr = json.loads(stripped)
                    if isinstance(arr, list) and arr:
                        entity_data = arr[0]
                except Exception:
                    entity_data = None
            # sanitize invalid control characters
            if entity_data is None:
                sanitized = "".join(
                    ch for ch in json_str if ch >= " " or ch in "\t\n\r"
                )
                try:
                    entity_data = json.loads(sanitized)
                except Exception:
                    entity_data = None
            if entity_data is None:
                logging.error(
                    "Invalid JSON returned by model when generating related entity. Raw output: %s",
                    gpt_output,
                )
                print(
                    f"[Error] Received invalid JSON from model when generating related entity '{entity.name}'; see log for details."
                )
                raise e
        # If parsed a list at top level, take the first dict if present
        if isinstance(entity_data, list):
            if entity_data and isinstance(entity_data[0], dict):
                entity_data = entity_data[0]
            else:
                logging.error(
                    "Unexpected JSON structure when generating related entity: %s", entity_data
                )
                print(
                    f"[Error] Received unexpected JSON structure when generating related entity '{entity.name}'; see log for details."
                )
                raise ValueError("Unexpected JSON structure")
        if not isinstance(entity_data, dict):
            logging.error(
                "Unexpected JSON structure when generating related entity: %s", entity_data
            )
            print(
                f"[Error] Received unexpected JSON structure when generating related entity '{entity.name}'; see log for details."
            )
            raise ValueError("Unexpected JSON structure")
        # If entity_data is a list, select the first dict element if available
        if isinstance(entity_data, list):
            if entity_data and isinstance(entity_data[0], dict):
                entity_data = entity_data[0]
            else:
                logging.error(
                    "Unexpected JSON structure when generating related entity: %s", entity_data
                )
                print(
                    f"[Warning] Received unexpected JSON structure when generating related entity '{entity.name}'; skipping."
                )
                return None
        # If not a dict, skip
        if not isinstance(entity_data, dict):
            logging.error(
                "Unexpected JSON structure when generating related entity: %s", entity_data
            )
            print(
                f"[Warning] Received unexpected JSON structure when generating related entity '{entity.name}'; skipping."
            )
            return None
        try:
            related = Entity(**entity_data)
            return related
        except Exception:
            logging.exception(
                "Failed to construct Entity from data when generating related entity: %s", entity_data
            )
            print(
                f"[Warning] Failed to construct related Entity for '{entity.name}'; skipping."
            )
            return None

    def post_process_data(self, entity_list: List[Entity]) -> List[DataPoint]:
        """Convert entities into a list of DataPoint objects.

        For each entity, we create three DataPoints corresponding to
        ``description``, ``objectives`` and ``purpose``.  Each
        DataPoint stores the name, description type and text, along
        with generated question, answer and key string.
        """
        dataset = []
        keywords = {"description", "objectives", "purpose"}

        for entity in entity_list:
            for keyword in keywords:
                datapoint = DataPoint(
                    name=entity.name,
                    description_type=keyword.lower(),
                    description=getattr(entity, keyword),
                )
                datapoint.Q, datapoint.A, datapoint.key_string = construct_prompts(
                    datapoint
                )
                dataset.append(datapoint)
        return dataset

    def augmenta_data_with_synthetic_QA(self, dataset: List[DataPoint]) -> List[DataPoint]:
        """Augment QA pairs by extending the question and answer.

        For each ``DataPoint`` in the dataset, we prompt the model to
        produce a more open‑ended question and a short answer based on
        the original QA pair.  The generated extended Q/A is stored
        back into the ``extended_Q`` and ``extended_A`` attributes of
        the ``DataPoint``.  Any errors encountered during parsing are
        printed to stderr.
        """
        # Set a new system prompt for the augmentation task
        self.system_prompt = (
            """You are given a question and answer pair, please extend the question to be open-ended and generate a short answer. 
                                For example, you could generate \"What is the objective of xxx and what do you think of it?\"
                                Make sure the answer is **only** based on information provided from the QA pair. In addition, please generate in the format of:
                                Q: ...
                                A: ... 
                            """
        )
        # Keep the system message in sync with the system prompt.  Without
        # this assignment, generate_response would still use the old
        # ``system_msg`` value from LocalGPT, leading to inconsistent
        # behaviour during augmentation.
        self.system_msg = self.system_prompt

        # Use a progress bar to show augmentation progress
        for data in tqdm(dataset, desc="Augmenting Q&A", leave=False):
            try:
                prompt = (
                    "Generate an extended Q and an A for this pair: "
                    + f"Q: {data.Q}\nA: {data.A}"
                )
                gpt_output = self.generate_response(prompt)
                # Parse the lines beginning with Q: and A:
                extended_q_match = re.search(r"Q: (.*)", gpt_output)
                extended_a_match = re.search(r"A: (.*)", gpt_output)
                if extended_q_match:
                    data.extended_Q = extended_q_match.group(1).strip()
                if extended_a_match:
                    data.extended_A = extended_a_match.group(1).strip()
            except Exception:
                # Log the full stack trace and continue with the next item
                logging.exception("Error augmenting Q&A.")
                continue
        return dataset

    def perturb_names(self, dataset: List[DataPoint]) -> List[DataPoint]:
        """Perturb the names appearing in the questions.

        For each DataPoint, we ask the model to generate a variant of
        the entity name (e.g. Margaret Thatcher -> Maggie Thatcher).  The
        question string ``data.Q`` is replaced with the perturbed
        version.  Errors are printed to stderr and the original
        question is kept in those cases.
        """
        # Use a progress bar to show perturbation progress
        for data in tqdm(dataset, desc="Perturbing names", leave=False):
            try:
                prompt = (
                    f"Perturb the names in the queries of the dataset (e.g. Margaret Thatcher -> Maggie Thatcher or Microsoft Research to MSR) for data point with name {data.name}."
                    + f"Return the question {data.Q} with the perturbed name. Make sure the perturbation is valid. Do NOT generate anything else."
                )
                gpt_output = self.generate_response(prompt)
                # Overwrite the question with the perturbed output
                data.Q = gpt_output.strip()
            except Exception:
                logging.exception("Error perturbing the names in the queries.")
                continue
        return dataset


def parser_args() -> argparse.Namespace:
    """Parse command line arguments.

    Arguments
    ---------
    --model_name : str, default 'qwen3:8b'
        Name of the Ollama model to use for generation.
    --endpoint_url : str, default 'http://localhost:11434'
        URL of the Ollama server.  Override this if your instance
        listens on a different host or port.
    --output_path : str, default 'dataset'
        Directory in which to store the output JSONL files.
    --generate_related_people : bool, default False
        If set, generate a related person for each entity.
    --raw_output_file : str
        File name to store the raw entities (one JSON per line).
    --output_file : str
        File name to store the processed QA pairs.
    --perturbed_output_file : str
        File name to store the dataset with perturbed names.
    --augmented_output_file : str
        File name to store the augmented QA pairs.
    """
    parser = argparse.ArgumentParser(description="Generate synthetic KBLaM data using a local LLM.")
    parser.add_argument(
        "--model_name",
        type=str,
        default='Qwen/Qwen3-8B',
        help="HF model id or local path (e.g. 'Qwen/Qwen3-8B'). If you use REST,传Ollama的tag。",
    )
    parser.add_argument(
        "--endpoint_url",
        type=str,
        default="hf-local",
        help="Set to 'hf-local' 走本地HF+NPU；或填 http://... 走REST（Ollama兼容）。",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset",
        help="Directory to save output files.",
    )
    parser.add_argument(
        "--generate_related_people",
        action="store_true",
        help="Generate related people for each entity.",
    )
    parser.add_argument(
        "--raw_output_file",
        type=str,
        default="synthetic_data_raw.json",
        help="File name for raw entities.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="synthetic_data_QA.json",
        help="File name for QA dataset.",
    )
    parser.add_argument(
        "--perturbed_output_file",
        type=str,
        default="synthetic_data_QA_perturbed.json",
        help="File name for perturbed questions.",
    )
    parser.add_argument(
        "--augmented_output_file",
        type=str,
        default="synthetic_data_QA_augmented.json",
        help="File name for augmented QA dataset.",
    )
    # Logging and run/session options
    parser.add_argument(
        "--run_root",
        type=str,
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs", "dataset_generation_logs"),
        help="Root directory for dataset generation logs (per-run folders).",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Identifier for this run; default is timestamp_modeltag.",
    )
    parser.add_argument(
        "--shard_name",
        type=str,
        default=None,
        help="Human-friendly shard name; defaults to shard-<shard_id>.",
    )
    # Track progress across runs.  The script will write the last processed
    # instruction index to this file.  On subsequent runs, the script
    # resumes from the next instruction after the recorded index.  The
    # default progress file name is ``progress.json`` inside the
    # ``output_path`` directory.  If you remove or delete this file,
    # the script will start from the beginning.
    parser.add_argument(
        "--progress_file",
        type=str,
        default="progress.json",
        help="File name for tracking progress when generating entities.",
    )
    parser.add_argument(
        "--max_per_data_type",
        type=int,
        default=None,
        help=(
            "Maximum number of (idea_source, data_type) combinations per data_type "
            "to generate.  If set, for each data type only the first N idea_sources "
            "will be used.  Leave unset to generate the full cross-product."
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="0=greedy, faster")
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Nucleus sampling probability mass (only effective when temperature>0).",
    )
    parser.add_argument("--max_tokens", type=int, default=256, help="cap new tokens per call")
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of shards (parallel processes)."
    )
    parser.add_argument(
        "--shard_id",
        type=int,
        default=0,
        help="This shard id in [0..num_shards-1]."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (optional)."
    )

    return parser.parse_args()


def main() -> None:
    args = parser_args()
    # --- init run_id / shard_name ---
    if not args.run_id:
        # Default run_id now only uses timestamp (no model suffix)
        args.run_id = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    if args.shard_name is None:
        args.shard_name = f"shard-{args.shard_id}"

    # --- setup centralized logging ---
    logger, files = setup_logging(args.run_root, args.run_id, shard_name=args.shard_name, tee_console=True)

    # Save config snapshot
    _ensure_dir(os.path.dirname(files["cfg"]))
    with open(files["cfg"], "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # Redirect DATA outputs into datasets/synthetc_data/<run_id>/shards/<shard>
    project_root = os.path.dirname(os.path.dirname(__file__))
    dataset_root = os.path.join(project_root, "datasets", "synthetic_data")
    args.output_path = os.path.join(dataset_root, args.run_id, "shards", args.shard_name)
    os.makedirs(args.output_path, exist_ok=True)

    logger.info(
        "Run start | model=%s endpoint=%s shard=%s/%s out=%s",
        args.model_name, args.endpoint_url, args.shard_name, args.num_shards, args.output_path,
    )

    if args.seed is not None:
        import random, numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        try:
            import torch
            torch.manual_seed(args.seed)
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.manual_seed_all(args.seed)
        except Exception:
            pass


    # Instantiate the data generator with the local model
    # data_generator = SyntheticDataGenerator(
    #     model_name=args.model_name,
    #     endpoint_url=args.endpoint_url,
    #     max_per_data_type=args.max_per_data_type,
    # )
    data_generator = SyntheticDataGenerator(
        model_name=args.model_name,
        endpoint_url=args.endpoint_url,
        max_per_data_type=args.max_per_data_type,
        temperature=args.temperature,
    top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    # Stage 1: generate raw entities incrementally.  We keep track of
    # the index of the instruction processed using a progress file.  If
    # the progress file exists, we resume from the next instruction.
    raw_output_file = os.path.join(args.output_path, args.raw_output_file)
    progress_file = os.path.join(args.output_path, args.progress_file)

    # Load existing entities if the raw file exists
    if os.path.exists(raw_output_file):
        with open(raw_output_file, "r", encoding="utf-8") as file:
            entity_list = [Entity(**json.loads(line)) for line in file]
    else:
        entity_list = []  # type: List[Entity]

    # Determine where to resume generating instructions
    # start_idx = 0
    # total_instructions = data_generator.get_instructions()
    # if os.path.exists(progress_file):
    #     try:
    #         with open(progress_file, "r", encoding="utf-8") as f:
    #             progress_data = json.load(f)
    #         start_idx = progress_data.get("instruction_index", 0)
    #     except Exception:
    #         logging.exception("Failed to read progress file; starting from beginning.")
    #         start_idx = 0


    total_instructions = data_generator.get_instructions()
    logger.info("Total instructions to process (pre-shard filter) = %s", len(total_instructions))

    # === 分片过滤：只保留本 shard 的指令 ===
    # if args.num_shards > 1:
    #     total_instructions = [
    #         instr for i, instr in enumerate(total_instructions)
    #         if i % args.num_shards == args.shard_id
    #     ]
        # ---- Shard the instruction list to avoid duplicates across processes
    if args.num_shards > 1:
        if not (0 <= args.shard_id < args.num_shards):
            raise ValueError(f"shard_id must be in [0, {args.num_shards}), got {args.shard_id}")
    total_instructions = [ins for i, ins in enumerate(total_instructions) if i % args.num_shards == args.shard_id]
    logger.info("Shard filter applied: shard_id=%s of %s -> %s items", args.shard_id, args.num_shards, len(total_instructions))
        # 进度文件也分片存放，互不干扰
    args.progress_file = f"progress.shard{args.shard_id}.json"


    # 分片后的进度文件（避免同目录误碰撞）
    base, ext = os.path.splitext(args.progress_file)
    if not ext:
        ext = ".json"
    progress_file = os.path.join(
        args.output_path,
        f"{base}_shard{args.shard_id}_of_{args.num_shards}{ext}"
    )

    # 读取“分片子列表”的进度
    start_idx = 0
    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r", encoding="utf-8") as f:
                progress_data = json.load(f)
            start_idx = progress_data.get("instruction_index", 0)
        except Exception:
            logging.exception("Failed to read progress file; starting from beginning.")
            start_idx = 0
    logger.info("Resuming from instruction index %s (of %s)", start_idx, len(total_instructions))



    # Collect new entities generated in this run for incremental processing
    new_entities: List[Entity] = []
    # Collect new datapoints generated in this run
    new_datapoints: List[DataPoint] = []

    # Only generate new entities if there are remaining instructions
    if start_idx < len(total_instructions):
        for seed in range(1):
            data_generator.set_seed(seed)
            # Iterate over instructions from start_idx
            for idx in tqdm(range(start_idx, len(total_instructions))):
                instruction = total_instructions[idx]
                try:
                    entity = data_generator.generate_entity(instruction)
                except Exception:
                    # Log the full exception for debugging and skip this instruction
                    logging.exception("Error generating entity")
                    append_jsonl(files["errors"], {
                        "ts": _time.time(), "stage": "entity", "status": "fail",
                        "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                        "error": "Error generating entity",
                    })
                    continue
                # If the generator returned None (due to unexpected JSON), skip saving
                if entity is None:
                    continue
                save_entity(entity, raw_output_file)
                entity_list.append(entity)
                new_entities.append(entity)
                append_jsonl(files["progress"], {
                    "ts": _time.time(), "stage": "entity", "status": "ok",
                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                    "name": getattr(entity, "name", None),
                })
                logger.info("Entity OK idx=%s name=%s", idx, getattr(entity, "name", "<unknown>"))

                # Optionally generate related people
                if args.generate_related_people:
                    try:
                        response = data_generator.generate_related_data(entity)
                    except Exception:
                        logging.exception("Error generating related entity")
                        # continue to next entity
                        append_jsonl(files["errors"], {
                            "ts": _time.time(), "stage": "related", "status": "fail",
                            "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                            "name": getattr(entity, "name", None),
                            "error": "Error generating related entity",
                        })
                        continue
                    # Skip if no valid related entity was returned
                    if response is None:
                        continue
                    save_entity(response, raw_output_file)
                    entity_list.append(response)
                    new_entities.append(response)
                    append_jsonl(files["progress"], {
                        "ts": _time.time(), "stage": "related", "status": "ok",
                        "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                        "name": getattr(response, "name", None),
                    })
                # Update the progress file after successfully processing
                try:
                    with open(progress_file, "w", encoding="utf-8") as f:
                        json.dump({"instruction_index": idx + 1}, f)
                except Exception:
                    logging.exception("Failed to update progress file.")

                # Heartbeat (every 50 items)
                if (idx - start_idx) % 50 == 0:
                    append_jsonl(files["heartbeat"], {
                        "ts": _time.time(), "run_id": args.run_id, "shard": args.shard_name,
                        "stage": "entity", "idx": idx
                    })
    else:
        logging.info("All instructions already processed; no new entities to generate.")

    # Stage 2: convert entities into QA pairs incrementally
    qa_output_file = os.path.join(args.output_path, args.output_file)
    # Load existing DataPoints if the file exists
    if os.path.exists(qa_output_file):
        with open(qa_output_file, "r", encoding="utf-8") as file:
            dataset = [DataPoint(**json.loads(line)) for line in file]
    else:
        dataset = []  # type: List[DataPoint]

    # Generate DataPoints only for newly generated entities
    if new_entities:
        # Post-process entities into QA datapoints
        new_datapoints = data_generator.post_process_data(new_entities)
        # Save datapoints with progress bar
        for dp in tqdm(new_datapoints, desc="Stage 2: Saving QA pairs", leave=False):
            save_entity(dp, qa_output_file)
        dataset.extend(new_datapoints)
        # Print summary for stage 2
        print(f"Stage 2 completed: added {len(new_datapoints)} new QA datapoints. Saved to {qa_output_file}.")
        append_jsonl(files["progress"], {
            "ts": _time.time(), "stage": "stage2_qa", "status": "ok",
            "run_id": args.run_id, "shard": args.shard_name, "added": len(new_datapoints),
            "file": qa_output_file,
        })
        logging.info("Stage2 done: %s datapoints -> %s", len(new_datapoints), qa_output_file)

    # Stage 3a: perturb names only for new datapoints
    perturbed_output_file = os.path.join(args.output_path, args.perturbed_output_file)
    # Stage 3b: augment questions and answers only for new datapoints
    augmented_output_file = os.path.join(args.output_path, args.augmented_output_file)
    # Process only if we generated any new datapoints
    if new_entities:
        # Only process perturbation and augmentation on newly created datapoints.
        recent_datapoints = list(new_datapoints) if new_datapoints else []
        if recent_datapoints:
            # Perturb names on the recent datapoints
            perturbed_new = data_generator.perturb_names(list(recent_datapoints))
            # Save perturbed questions with progress bar
            for data in tqdm(perturbed_new, desc="Stage 3a: Saving perturbed questions", leave=False):
                save_entity(data, perturbed_output_file)
            print(f"Stage 3a completed: perturbed {len(perturbed_new)} questions. Saved to {perturbed_output_file}.")
            append_jsonl(files["progress"], {
                "ts": _time.time(), "stage": "stage3a_perturb", "status": "ok",
                "run_id": args.run_id, "shard": args.shard_name, "count": len(perturbed_new),
                "file": perturbed_output_file,
            })
            # Augment questions and answers on the recent datapoints
            augmented_new = data_generator.augmenta_data_with_synthetic_QA(list(recent_datapoints))
            for data in tqdm(augmented_new, desc="Stage 3b: Saving augmented QA", leave=False):
                save_entity(data, augmented_output_file)
            print(f"Stage 3b completed: augmented {len(augmented_new)} QA pairs. Saved to {augmented_output_file}.")
            append_jsonl(files["progress"], {
                "ts": _time.time(), "stage": "stage3b_augment", "status": "ok",
                "run_id": args.run_id, "shard": args.shard_name, "count": len(augmented_new),
                "file": augmented_output_file,
            })


if __name__ == "__main__":
    # Wrap the main function in a try/except block so that any uncaught
    # exceptions are logged.  Rethrow the exception after logging to
    # preserve the default behaviour (crashing the program and showing
    # the traceback) while still recording it in the log file.
    try:
        main()
    except Exception:
        logging.exception("Unexpected error in gen_synthetic_data")
        raise