"""
Synthetic data generation for KBLaM using the Qwen API (DashScope).

This script produces synthetic knowledge-base triples and question–answer pairs
for instruction tuning.  It replaces the original Azure OpenAI dependency
with a Qwen model served through the DashScope OpenAI-compatible REST API.
You can specify the model via ``--model_name`` (e.g. ``qwen-plus``) and the
DashScope base URL via ``--endpoint_url``.  When the endpoint is omitted the
client automatically falls back to the default DashScope URL.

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
on the training pipeline to use an embedding model (e.g. ``text-embedding-3-large``) or another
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
from pathlib import Path
from itertools import product
from collections import Counter, deque, defaultdict
import random
from typing import Tuple, List, Optional, Any, Dict

from tqdm import tqdm

# Import LocalGPT instead of the Azure GPT client. LocalGPT
# communicates with the Qwen DashScope endpoint by default.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (SRC_ROOT, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kblam.gpt_session import LocalGPT
from kblam.utils.data_utils import DataPoint, Entity, save_entity

import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler

# === Normalization & Validation Helpers (module level) ===
import re as _re
import unicodedata as _ud

_ASCII_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201C": '"', "\u201D": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00A0": " ",
}
_NON_ASCII = _re.compile(r"[^\x00-\x7F]")
YOU_RE = _re.compile(r"\b(you|your|yours)\b", _re.I)

def ascii_clean(s: str) -> str:
    if not s:
        return s
    s = "".join(_ASCII_MAP.get(ch, ch) for ch in s)
    return _ud.normalize("NFKC", s)

def sanitize_entity(ent) -> Any:
    try:
        ent.name = ascii_clean(getattr(ent, "name", "") or "")
        ent.description = ascii_clean(getattr(ent, "description", "") or "")
        ent.objectives = ascii_clean(getattr(ent, "objectives", "") or "")
        ent.purpose = ascii_clean(getattr(ent, "purpose", "") or "")
    except Exception:
        pass
    return ent

def is_ascii_entity(ent) -> bool:
    try:
        return not (_NON_ASCII.search(ent.name or "")
                    or _NON_ASCII.search(ent.description or "")
                    or _NON_ASCII.search(ent.objectives or "")
                    or _NON_ASCII.search(ent.purpose or ""))
    except Exception:
        return True

def end_with_punct(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return s
    if not _re.search(r'[.!?]"?$', s):
        s += "."
    return s

def wc(s: str) -> int:
    return len(_re.findall(r"\b\w+\b", s or ""))

# KPI: number/percent + time window
NUMERIC_RE = _re.compile(r"\b\d{1,4}(?:\.\d+)?\s?(%|percent|pct)?\b", _re.I)
TIMEWINDOW_RE = _re.compile(r"\b(within|by|over|in)\s+(the\s+next\s+)?\d+\s+(day|week|month|quarter|year)s?\b", _re.I)

def kpi_like(s: str) -> bool:
    if not s:
        return False
    has_num = bool(NUMERIC_RE.search(s))
    has_win = bool(TIMEWINDOW_RE.search(s))
    return has_num and has_win

# ---- Balanced JSON extractor (shared) ----
def _extract_first_json_balanced(text: Optional[str]) -> Optional[str]:
    """Extract the first top-level JSON object by balanced brace scanning.

    Strips <think> or other HTML-like tags and Markdown code fences.
    Returns the substring from the first '{' that closes at depth 0, or None.
    """
    if not text:
        return None
    s = re.sub(r"<[^>]+>.*?</[^>]+>", "", text, flags=re.DOTALL)
    s = re.sub(r"```(?:json)?(.*?)```", r"\1", s, flags=re.DOTALL).strip()
    depth, start = 0, -1
    for i, ch in enumerate(s):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            if depth:
                depth -= 1
                if depth == 0 and start != -1:
                    return s[start:i+1]
    return None

def validate_lengths_and_kpi(ent) -> Dict[str, str]:
    """Return empty dict if OK; else {field: reason}."""
    e: Dict[str, str] = {}
    # Third-person: no you/your
    for fld in ("description", "objectives", "purpose"):
        txt = getattr(ent, fld, "") or ""
        if YOU_RE.search(txt):
            e[fld] = "must be third-person (no 'you/your')"

    # Length limits
    d_len = wc(getattr(ent, "description", ""))
    o_len = wc(getattr(ent, "objectives", ""))
    p_len = wc(getattr(ent, "purpose", ""))
    if not (25 <= d_len <= 45): e["description"] = f"word count {d_len} not in 25-45"
    if not (20 <= o_len <= 40): e["objectives"] = f"word count {o_len} not in 20-40"
    if not (20 <= p_len <= 40): e["purpose"] = f"word count {p_len} not in 20-40"

    # Ending punctuation
    for fld in ("description","objectives","purpose"):
        txt = getattr(ent, fld, "") or ""
        if not _re.search(r'[.!?]"?$', txt.strip()):
            e[fld] = "must end with punctuation"

    # KPI in objectives
    if not kpi_like(getattr(ent, "objectives", "") or ""):
        e["objectives"] = (e.get("objectives","") + " missing KPI (number+time window)").strip()

    return e

# Absurdity/illegality quick filter
ABSURD = {
    "underground fighting ring","drone that shoots","on the moon",
    "intergalactic","time travel","mob","mafia","assassin","illegal",
    "instagram-worthy","extreme ironing"
}

def looks_absurd(ent) -> bool:
    try:
        low = (" ".join([getattr(ent, "description", "") or "",
                          getattr(ent, "objectives", "") or "",
                          getattr(ent, "purpose", "") or ""])).lower()
        return any(k in low for k in ABSURD)
    except Exception:
        return False

# Global seen-names (cross-shard) helpers
def load_seen_names(path: str) -> set:
    s = set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                nm = (line.strip() or "").lower()
                if nm:
                    s.add(nm)
    except Exception:
        pass
    return s

def add_seen_name(path: str, name: str) -> None:
    try:
        import fcntl
        with open(path, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(((name or "").strip() + "\n"))
            f.flush(); os.fsync(f.fileno())
            fcntl.flock(f, fcntl.LOCK_UN)
    except Exception:
        with open(path, "a", encoding="utf-8") as f:
            f.write(((name or "").strip() + "\n"))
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

    # Keep handler list generic to satisfy type checkers
    handlers: List[logging.Handler] = [run_handler]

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
    """Generate synthetic entities and QA pairs using Qwen via DashScope.

    This class inherits from :class:`LocalGPT` and thus uses the Qwen
    model hosted on DashScope to generate entity names, descriptions
    and related data.  It defines a system prompt and additional
    templates to structure the generation.
    """

    def __init__(
        self,
        model_name: str,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_per_data_type: Optional[int] = None,
        **kwargs,
    ) -> None:
        # System prompt for entity generation (English-only)
        self.system_prompt = (
            "You are an AI system that generates synthetic data examples in JSON format. "
            "Always write in natural, fluent English. Do not use non-English characters."
        )
        # Ensure LocalGPT's active system role matches the English-only prompt
        self.system_msg = self.system_prompt

        # JSON schema for generated entities
        # Explicitly instruct the model to return exactly one JSON
        # object and to avoid arrays or bullet lists.
        self.entity_format_prompt = """
            \nMake sure to generate a single data point in the following JSON format and nothing else:
            {
                "name": "{name}",
                "description": "{description}",
                "objectives": "{objectives}",
                "purpose": "{purpose}"
            }
            Language: English only. Do not output any non-English characters.
            Do not output any lists, arrays, multiple objects, or additional commentary.
        """

        # Second‑phase prompt: generate description, objectives and purpose
        self.prompt_2nd_phase = (
            """
            Now for each of the names generated, generate a short description, short objectives, and a purpose for the data point.
            Please ensure that the generated content has LOW correlation with the name.
            Use English only. Avoid any non-English characters.
            Make the data point styles diverse using a mixture of formal and informal language.
        """
            + self.entity_format_prompt
            + " Do **NOT** generate anything else."
        )

        # Categories to seed name generation.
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
        self.max_per_data_type = max_per_data_type

        # Extract custom kwargs (do not forward to LocalGPT)
        _name_temp = float(kwargs.pop("name_temperature", 0.9))
        _json_temp = float(kwargs.pop("json_temperature", 0.0))
        _repair_temp = float(kwargs.pop("repair_temperature", 0.0))

        # Initialise the LocalGPT client with the provided model and endpoint
        super().__init__(
            model_name=model_name,
            endpoint_url=endpoint_url,
            api_key=api_key,
            system_msg=self.system_msg,
            **kwargs,
        )
        # Per-stage temperatures
        self.name_temperature = _name_temp
        self.json_temperature = _json_temp
        self.repair_temperature = _repair_temp
        # Verify connectivity to the local model
        try:
            test_messages = [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "ping"},
            ]
            resp = self.api_call_chat(test_messages)
            if resp is not None:
                logging.info(
                    "Connected to Qwen model '%s' via %s",
                    model_name,
                    endpoint_url or "default DashScope endpoint",
                )
        except Exception:
            logging.exception(
                "Failed to connect to Qwen model '%s' via %s",
                model_name,
                endpoint_url or "default DashScope endpoint",
            )
            raise
        # Domain buckets for Phase-2 diversification (rep-based rotation)
        self.domain_buckets = [
            "technology","healthcare","finance","education","arts",
            "environment","logistics","sports","travel","manufacturing",
            "energy","public sector","non-profit","retail","hospitality"
        ]
        # Lightweight phrase motif suppression (per-process window)
        self.ban_candidates = [
            "artisanal bakery","vibrant street art","family-owned",
            "non-profit organization","mouth-watering","go-to destination",
            "nestled in","heart of","instagram-worthy","hole-in-the-wall",
            "quaint","cozy atmosphere","handcrafted sourdough"
        ]
        # Lower threshold so small batches can trigger suppression
        self.ban_threshold = 10
        self._phrase_counter = Counter()
        self._phrase_window = deque(maxlen=2000)
        # Recent shingles per name for near-dup filtering
        self.recent_by_name = defaultdict(list)

    def _normalize_3gram(self, txt: str) -> List[str]:
        try:
            import re as _re
            t = _re.sub(r"[^a-z0-9\s]", " ", (txt or "").lower())
            toks = t.split()
            return [" ".join(toks[i:i+3]) for i in range(max(0, len(toks)-2))]
        except Exception:
            return []

    def near_dup_same_name(self, ent: "Entity", name_key: str, threshold: float = 0.85, tail: int = 20) -> bool:
        cur = set(self._normalize_3gram(" ".join([
            getattr(ent, "description", "") or "",
            getattr(ent, "objectives", "") or "",
            getattr(ent, "purpose", "") or "",
        ])))
        try:
            for prev in self.recent_by_name[name_key][-tail:]:
                inter = len(cur & prev)
                union = len(cur | prev) or 1
                if inter / union >= threshold:
                    return True
            # Not near-dup; record for future comparisons
            self.recent_by_name[name_key].append(cur)
        except Exception:
            pass
        return False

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
            for idea_src, data_type in product(self.idea_sources, self.data_types):
                instructions.append(
                    f"Generate a {data_type} name inspired by {idea_src}. "
                    "Return only one proper-noun-style name (1–3 words, ASCII, no punctuation)."
                )
        else:
            # Restricted number per data_type
            k = int(self.max_per_data_type)
            # Randomly sample K idea_sources per data_type to avoid front-of-list bias
            limited_sources = (random.sample(self.idea_sources, k)
                               if k <= len(self.idea_sources) else list(self.idea_sources))
            for data_type in self.data_types:
                for idea_src in limited_sources:
                    instructions.append(
                        f"Generate a {data_type} name inspired by {idea_src}. "
                        "Return only one proper-noun-style name (1–3 words, ASCII, no punctuation)."
                    )
        return instructions

        
    def generate_entity(self, instruction: str, rep: int = 0) -> Optional[Entity]:
        """Generate a single entity (name + description/objectives/purpose).

        Phase 1: generate a name
        Phase 2: generate {name, description, objectives, purpose} as ONE JSON object
        """
        # ---------------- Phase 1: name ----------------
        ban_list = [
            "Nova","Astro","Stellar","Lumina","Quantum","Apex","Delta","Zeta","Omni","Hyper","Alpha","Eclipse","Aurora"
        ]
        ban_clause = "Do NOT start with: " + ", ".join(ban_list) + "."
        prompt = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": (
                instruction +
                "\nReturn ONE proper-noun name only (1–3 words), ASCII letters/spaces only, no punctuation, no quotes." +
                f"\n{ban_clause}"
            )},
        ]
        prev_temp = getattr(self, "temperature", None)
        try:
            self.temperature = float(self.name_temperature)
            gpt_name = self.api_call_chat(prompt)
        finally:
            if prev_temp is not None:
                self.temperature = prev_temp

        # ---------------- Phase 2: full JSON ----------------
        # Inject diversification hint with a random tag and rep-based domain rotation
        salt2 = str(_time.time_ns() % 1_000_000)  # type: ignore[name-defined]
        domain_hint = self.domain_buckets[rep % len(self.domain_buckets)] if self.domain_buckets else "technology"
        # Build avoid list from hot motifs
        hot = [p for p in self.ban_candidates if self._phrase_counter.get(p, 0) >= self.ban_threshold]
        avoid_hint = ("\nAvoid these overused phrases and motifs: " + ", ".join(hot)) if hot else ""
        diversify_hint = (
            f"Use the '{domain_hint}' domain for this attempt. "
            "Vary tone, jargon, and goals from previous attempts with the same name. "
            "Avoid reusing any earlier phrasing or motifs. "
            "Random tag: " + salt2 + avoid_hint
        )
        style_guard = (
            "Write in neutral, third-person expository tone. "
            "No second person ('you'), no narrative openings, no jokes or satire. "
            "Keep claims plausible and realistic; avoid illegal activities or sci-fi unless the name clearly implies fiction. "
            "Start each field with the entity subject; avoid scene-setting or sensory descriptions. "
            "Length limits: description 25–45 words; objectives 20–40 words with at least one measurable KPI; purpose 20–40 words."
        )
        # Compact Phase-2 prompt to reduce tokens & latency
        compact_prompt = (
            f'Given the name: "{(gpt_name or "").strip()}". '
            "Return ONE JSON with keys exactly: name, description, objectives, purpose. "
            'Copy the same "name". '
            "Rules: English ASCII; third-person; description 25–45 words; "
            "objectives 20–40 words and MUST include at least one KPI (number or percent + time window); "
            "purpose 20–40 words; each field ends with punctuation. "
            "Avoid tight semantic coupling to the name; keep content realistic. "
            + diversify_hint
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": compact_prompt},
        ]
        prev_temp = getattr(self, "temperature", None)
        try:
            self.temperature = float(self.json_temperature)
            gpt_output = self.api_call_chat(messages)
        finally:
            if prev_temp is not None:
                self.temperature = prev_temp

        # ---- helper: extract first {...} JSON, stripping <think> / code fences
        def _extract_first_json(text: Optional[str]) -> Optional[str]:
            if not text:
                return None
            s = re.sub(r"<[^>]+>.*?</[^>]+>", "", text, flags=re.DOTALL)
            s = re.sub(r"```(?:json)?(.*?)```", r"\1", s, flags=re.DOTALL).strip()
            depth = 0
            start = -1
            for i, ch in enumerate(s):
                if ch == '{':
                    if depth == 0:
                        start = i
                    depth += 1
                elif ch == '}':
                    if depth:
                        depth -= 1
                        if depth == 0 and start != -1:
                            return s[start:i+1]
            return None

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
            prev_temp = getattr(self, "temperature", None)
            try:
                self.temperature = float(self.json_temperature)
                gpt_output2 = self.api_call_chat(retry_messages)
            finally:
                if prev_temp is not None:
                    self.temperature = prev_temp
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

    # ---- build Entity with strict validation and one-shot repair

        try:
            filtered_entity_data = {
                k: v
                for k, v in entity_data.items()
                if k in {"name", "description", "objectives", "purpose"}
            }
            entity = Entity(**filtered_entity_data)
            entity = sanitize_entity(entity)
        except Exception:
            logging.exception("Failed to construct Entity from parsed data: %s", entity_data)
            print("[Warning] Failed to construct Entity; skipping this entity.")
            return None

        # quick filters
        if looks_absurd(entity):
            return None
        if not is_ascii_entity(entity):
            return None
        # simple name shape: 1-3 tokens ASCII letters
        try:
            import re as _rx
            if not _rx.match(r"^[A-Za-z]+(?: [A-Za-z]+){0,2}$", (entity.name or "").strip()):
                return None
        except Exception:
            pass

        entity.description = end_with_punct(entity.description or "")
        entity.objectives = end_with_punct(entity.objectives or "")
        entity.purpose = end_with_punct(entity.purpose or "")

        errs = validate_lengths_and_kpi(entity)
        if not errs:
            return entity

        # one-shot repair request
        repair_prompt = (
            f"You previously returned a JSON object with keys name, description, objectives, purpose.\n\n"
            f"STRICTLY FIX the text to satisfy ALL constraints:\n"
            f"- English ASCII only; third-person (no \"you/your\").\n"
            f"- description: 25–45 words; objectives: 20–40 words and include at least one KPI with a number/percent + time window; purpose: 20–40 words.\n"
            f"- Each field must end with punctuation.\n"
            f"- Neutral, expository tone; no narrative openings or jokes.\n\n"
            f"Return ONLY one JSON object with the SAME keys and the SAME name value (\"{entity.name}\"). Change ONLY description/objectives/purpose."
        )
        retry_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": repair_prompt},
            {"role": "assistant", "content": json.dumps({
                "name": entity.name,
                "description": entity.description,
                "objectives": entity.objectives,
                "purpose": entity.purpose,
            }, ensure_ascii=False)},
        ]
        prev_temp = getattr(self, "temperature", None)
        try:
            self.temperature = float(self.repair_temperature)
            gpt_fix = self.api_call_chat(retry_messages)
        finally:
            if prev_temp is not None:
                self.temperature = prev_temp
        json_fix = _extract_first_json(gpt_fix)
        if not json_fix:
            return None
        try:
            fix_data = json.loads(json_fix)
            filtered_fix_data = {
                k: v
                for k, v in fix_data.items()
                if k in {"name", "description", "objectives", "purpose"}
            }
            entity2 = Entity(**filtered_fix_data)
            entity2 = sanitize_entity(entity2)
        except Exception:
            return None

        entity2.description = end_with_punct(entity2.description or "")
        entity2.objectives = end_with_punct(entity2.objectives or "")
        entity2.purpose = end_with_punct(entity2.purpose or "")

        if looks_absurd(entity2):
            return None
        if not is_ascii_entity(entity2):
            return None
        if validate_lengths_and_kpi(entity2):
            return None
        return entity2

    def generate_entity_singlecall(self, instruction: str, rep: int = 0) -> Optional[Entity]:
        """Single-call generation: name + JSON in one request.

        Returns a validated Entity or None.
        """
        # diversity hint
        salt = str(_time.time_ns() % 1_000_000)
        domain_hint = self.domain_buckets[rep % len(self.domain_buckets)] if self.domain_buckets else "technology"
        compact = (
            "Generate ONE entity as JSON with keys: name, description, objectives, purpose. "
            "Name must look like a proper noun (1–3 English words). "
            "Rules: English ASCII; third-person; description 25–45 words; "
            "objectives 20–40 words and include at least one KPI (number or percent + time window); "
            "purpose 20–40 words; each field ends with punctuation. "
            "Avoid illegal/sci-fi content; keep realistic. "
            f"Use the '{domain_hint}' domain for this attempt. Random tag: {salt}."
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": instruction + "\n" + compact},
        ]
        prev_temp = getattr(self, "temperature", None)
        try:
            self.temperature = float(self.json_temperature)
            out = self.api_call_chat(messages)
        finally:
            if prev_temp is not None:
                self.temperature = prev_temp

        json_str = _extract_first_json_balanced(out)
        if not json_str:
            return None
        try:
            entity_data = json.loads(json_str)
        except json.JSONDecodeError:
            sanitized = "".join(ch for ch in json_str if ch >= " " or ch in "\t\n\r")
            entity_data = json.loads(sanitized)

        if isinstance(entity_data, list):
            if entity_data and isinstance(entity_data[0], dict):
                entity_data = entity_data[0]
            else:
                return None
        if not isinstance(entity_data, dict):
            return None
        try:
            filtered_entity_data = {
                k: v
                for k, v in entity_data.items()
                if k in {"name", "description", "objectives", "purpose"}
            }
            entity = Entity(**filtered_entity_data)
            entity = sanitize_entity(entity)
        except Exception:
            return None

        if looks_absurd(entity):
            return None
        if not is_ascii_entity(entity):
            return None
        try:
            import re as _rx
            if not _rx.match(r"^[A-Za-z]+(?: [A-Za-z]+){0,2}$", (entity.name or "").strip()):
                return None
        except Exception:
            pass

        entity.description = end_with_punct(entity.description or "")
        entity.objectives = end_with_punct(entity.objectives or "")
        entity.purpose = end_with_punct(entity.purpose or "")

        errs = validate_lengths_and_kpi(entity)
        if not errs:
            return entity

        # repair once
        repair_prompt = (
            f"You previously returned a JSON object with keys name, description, objectives, purpose.\n\n"
            f"STRICTLY FIX the text to satisfy ALL constraints:\n"
            f"- English ASCII only; third-person (no \"you/your\").\n"
            f"- description: 25–45 words; objectives: 20–40 words and include at least one KPI with a number/percent + time window; purpose: 20–40 words.\n"
            f"- Each field must end with punctuation.\n"
            f"- Neutral, expository tone; no narrative openings or jokes.\n\n"
            f"Return ONLY one JSON object with the SAME keys and the SAME name value (\"{entity.name}\"). Change ONLY description/objectives/purpose."
        )
        retry_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": repair_prompt},
            {"role": "assistant", "content": json.dumps({
                "name": entity.name,
                "description": entity.description,
                "objectives": entity.objectives,
                "purpose": entity.purpose,
            }, ensure_ascii=False)},
        ]
        prev_temp = getattr(self, "temperature", None)
        try:
            self.temperature = float(self.repair_temperature)
            gpt_fix = self.api_call_chat(retry_messages)
        finally:
            if prev_temp is not None:
                self.temperature = prev_temp
        json_fix = _extract_first_json_balanced(gpt_fix)
        if not json_fix:
            return None
        try:
            fix_data = json.loads(json_fix)
            entity2 = Entity(**fix_data)
            entity2 = sanitize_entity(entity2)
        except Exception:
            return None
        entity2.description = end_with_punct(entity2.description or "")
        entity2.objectives = end_with_punct(entity2.objectives or "")
        entity2.purpose = end_with_punct(entity2.purpose or "")
        if looks_absurd(entity2):
            return None
        if not is_ascii_entity(entity2):
            return None
        if validate_lengths_and_kpi(entity2):
            return None
        return entity2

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
    #         json_str = obj_match.group(0)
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
            f"Generate ONE related person for entity '{entity.name}'. "
            f"Context: {entity.description} "
            "Return ONE JSON with keys exactly: name, description, objectives, purpose. "
            "English ASCII only; third-person; realistic; each field ends with punctuation. "
            "Objectives MUST include at least one measurable KPI (number or percent + time window)."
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
        json_str = _extract_first_json_balanced(gpt_output)
        if not json_str:
            # Fallback: use cleaned text directly if needed (rare)
            cleaned = re.sub(r"<[^>]+>.*?</[^>]+>", "", gpt_output, flags=re.DOTALL).strip()
            m = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
            json_str = m.group(0) if m else cleaned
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
                _text = gpt_output or ""
                extended_q_match = re.search(r"^Q:\s*(.*)", _text, flags=re.MULTILINE)
                extended_a_match = re.search(r"^A:\s*(.*)", _text, flags=re.MULTILINE)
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
                data.Q = (gpt_output or "").strip()
            except Exception:
                logging.exception("Error perturbing the names in the queries.")
                continue
        return dataset


def parser_args() -> argparse.Namespace:
    """Parse command line arguments.

    Arguments
    ---------
    --model_name : str, default 'qwen-plus'
        Name of the Qwen model to use for generation.
    --endpoint_url : str, default DashScope base URL
        DashScope base URL. Override this if you are targeting a
        regional endpoint or proxy.
    --api_key : str
        DashScope API key (optional; falls back to environment/.env).
    --global_seen_file : str
        Optional path to a global seen-names registry shared across runs.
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
    parser = argparse.ArgumentParser(description="Generate synthetic KBLaM data using the Qwen API.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="qwen-plus",
        help="DashScope deployment/model name (e.g. 'qwen-plus').",
    )
    parser.add_argument(
        "--endpoint_url",
        type=str,
        default=None,
        help="DashScope base URL (defaults to https://dashscope.aliyuncs.com/compatible-mode/v1 if omitted).",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="DashScope API key. If omitted, the script reads DASHSCOPE_API_KEY from the environment or .env file.",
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
        "--names_per_instruction",
        type=int,
        default=1,
        help="Repeat entity generation K times per instruction to scale dataset size (default=1).",
    )
    parser.add_argument(
        "--dedup_key",
        type=str,
        choices=["name", "json", "none"],
        default="name",
        help="Online dedup key: name | json | none (default: name).",
    )
    parser.add_argument(
        "--retry_on_dup",
        type=int,
        default=2,
        help="When a duplicate is detected, retry up to R times with salt (default=2).",
    )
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
    parser.add_argument(
        "--disable_stage3",
        action="store_true",
        default=True,
        help="Disable Stage 3 (perturbation and augmentation) for speed (default: True).",
    )
    parser.add_argument(
        "--enable_stage3",
        action="store_true",
        help="Enable Stage 3 explicitly (overrides --disable_stage3).",
    )
    parser.add_argument(
        "--heartbeat_every",
        type=int,
        default=50,
        help="Emit a heartbeat record every N processed instructions (default=50).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=["en", "any"],
        default="en",
        help="Language constraint for outputs. 'en' enforces English (ASCII) by default.",
    )
    parser.add_argument(
        "--allow_unicode",
        action="store_true",
        help="Allow non-ASCII characters in outputs (overrides --lang en filter).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Repeat the instruction list E times with different salts (linear scale-up).",
    )
    parser.add_argument(
        "--max_repeats_per_name",
        type=int,
        default=1,
        help="Per-shard soft cap for how many entities can share the same name; -1 disables the cap (default: 1).",
    )
    # Performance and control knobs
    parser.add_argument("--name_temperature", type=float, default=0.9, help="sampling temp for NAME generation")
    parser.add_argument("--json_temperature", type=float, default=0.0, help="sampling temp for JSON generation")
    parser.add_argument("--repair_temperature", type=float, default=0.0, help="sampling temp for repair call")
    parser.add_argument("--progress_every", type=int, default=100, help="write progress.json every N instructions")
    parser.add_argument("--seen_flush_every", type=int, default=200, help="batch size to flush seen_names to disk")
    parser.add_argument("--single_call", action="store_true", help="generate name+JSON in a single call (optional)")
    parser.add_argument("--no_fsync_seen", action="store_true", help="do not fsync seen_names file (faster)")
    parser.add_argument(
        "--global_seen_file",
        type=str,
        default=None,
        help="Path to a global seen-names registry shared across runs. Defaults to datasets/synthetic_data/global_seen_names.txt.",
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

    # Redirect DATA outputs into datasets/synthetic_data/<run_id>/shards/<shard>
    project_root = os.path.dirname(os.path.dirname(__file__))
    dataset_root = os.path.join(project_root, "datasets", "synthetic_data")
    args.output_path = os.path.join(dataset_root, args.run_id, "shards", args.shard_name)
    os.makedirs(args.output_path, exist_ok=True)
    # Global and per-run seen-name registries
    run_seen_file = os.path.join(os.path.dirname(args.output_path), "seen_names.txt")
    global_seen_file = args.global_seen_file or os.path.join(dataset_root, "global_seen_names.txt")
    _ensure_dir(os.path.dirname(global_seen_file))
    run_seen_names = set(load_seen_names(run_seen_file))
    global_seen_names = set(load_seen_names(global_seen_file))
    all_seen_names = set(global_seen_names)
    all_seen_names.update(run_seen_names)

    logger.info(
        "Run start | model=%s endpoint=%s shard=%s/%s out=%s",
        args.model_name, args.endpoint_url, args.shard_name, args.num_shards, args.output_path,
    )

    if args.seed is not None:
        import random
        random.seed(args.seed)
        # numpy optional
        try:
            import numpy as np  # type: ignore
            np.random.seed(args.seed)
        except Exception:
            logger.info("numpy not available; skip np.random.seed")
        # torch optional (incl. NPU)
        try:
            import torch  # type: ignore
            torch.manual_seed(args.seed)
            npu = getattr(torch, "npu", None)
            if npu and callable(getattr(npu, "is_available", None)) and npu.is_available():
                if callable(getattr(npu, "manual_seed_all", None)):
                    npu.manual_seed_all(args.seed)
        except Exception:
            logger.info("torch not available; skip torch seeding")


    # Instantiate the data generator with the local model
    # data_generator = SyntheticDataGenerator(
    #     model_name=args.model_name,
    #     endpoint_url=args.endpoint_url,
    #     max_per_data_type=args.max_per_data_type,
    # )
    data_generator = SyntheticDataGenerator(
        model_name=args.model_name,
        endpoint_url=args.endpoint_url,
        api_key=args.api_key,
        max_per_data_type=args.max_per_data_type,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        name_temperature=args.name_temperature,
        json_temperature=args.json_temperature,
        repair_temperature=args.repair_temperature,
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

    # --- Online dedup set (preload from existing raw) ---
    seen_keys = set()
    def _key_from_entity(ent: Entity) -> str:
        if args.dedup_key == "none":
            return ""
        if args.dedup_key == "json":
            return json.dumps(
                {
                    "name": ent.name,
                    "description": ent.description,
                    "objectives": ent.objectives,
                    "purpose": ent.purpose,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        # default: name
        return (ent.name or "").strip().lower()

    if entity_list:
        for ent in entity_list:
            try:
                k0 = _key_from_entity(ent)
                if k0:
                    seen_keys.add(k0)
            except Exception:
                # best-effort preload
                pass
            try:
                nm0 = (getattr(ent, "name", "") or "").strip().lower()
                if nm0:
                    run_seen_names.add(nm0)
                    global_seen_names.add(nm0)
                    all_seen_names.add(nm0)
            except Exception:
                pass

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
    # Repeat instruction list to scale up data without expanding catalogs
    if int(getattr(args, "epochs", 1) or 1) > 1:
        total_instructions = total_instructions * int(args.epochs)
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


    # 分片后的进度文件（避免同目录误碰撞）
    if args.num_shards > 1:
        progress_file = os.path.join(
            args.output_path,
            f"progress.shard{args.shard_id}_of_{args.num_shards}.json"
        )
    else:
        progress_file = os.path.join(args.output_path, args.progress_file)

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
    # Per-shard soft name cap
    name_counts: Counter[str] = Counter()

    if entity_list:
        for ent in entity_list:
            try:
                nm0 = (getattr(ent, "name", "") or "").strip().lower()
                if nm0:
                    name_counts[nm0] += 1
            except Exception:
                pass

    # --- Batched seen-name flushing (per-run + global) ---
    pending_seen_run: List[str] = []
    pending_seen_global: List[str] = []
    flush_threshold = max(1, int(getattr(args, "seen_flush_every", 200) or 200))

    def _append_seen(path: str, names: List[str]) -> None:
        if not names:
            return
        _ensure_dir(os.path.dirname(path))
        try:
            import fcntl  # type: ignore
            with open(path, "a", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write("\n".join(names) + "\n")
                f.flush()
                if not getattr(args, "no_fsync_seen", False):
                    os.fsync(f.fileno())
                fcntl.flock(f, fcntl.LOCK_UN)
        except Exception:
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(names) + "\n")

    def flush_seen_batch(force: bool = False) -> None:
        nonlocal pending_seen_run, pending_seen_global
        if not force and not pending_seen_run and not pending_seen_global:
            return
        if pending_seen_run:
            _append_seen(run_seen_file, pending_seen_run)
            pending_seen_run = []
        if pending_seen_global:
            _append_seen(global_seen_file, pending_seen_global)
            pending_seen_global = []

    atexit.register(lambda: flush_seen_batch(force=True))

    # --- Buffered progress logging (reduce I/O) ---
    progress_buf: List[dict] = []
    _progress_batch = max(1, int(getattr(args, "progress_every", 100) or 100))
    def log_progress(obj: dict) -> None:
        nonlocal progress_buf
        progress_buf.append(obj)
        if len(progress_buf) >= _progress_batch:
            try:
                _ensure_dir(os.path.dirname(files["progress"]))
                with open(files["progress"], "a", encoding="utf-8") as f:
                    for rec in progress_buf:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                progress_buf = []
            except Exception:
                # fallback to per-line writes
                for rec in progress_buf:
                    append_jsonl(files["progress"], rec)
                progress_buf = []
    def flush_progress() -> None:
        nonlocal progress_buf
        if not progress_buf:
            return
        try:
            _ensure_dir(os.path.dirname(files["progress"]))
            with open(files["progress"], "a", encoding="utf-8") as f:
                for rec in progress_buf:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            progress_buf = []
        except Exception:
            for rec in progress_buf:
                append_jsonl(files["progress"], rec)
            progress_buf = []
    atexit.register(flush_progress)

    try:
        # Only generate new entities if there are remaining instructions
        if start_idx < len(total_instructions):
            for seed in range(1):
                data_generator.set_seed(seed)
                # Iterate over instructions from start_idx
                for idx in tqdm(range(start_idx, len(total_instructions))):
                    instruction = total_instructions[idx]
                    # Repeat per instruction to scale
                    for rep in range(max(1, int(args.names_per_instruction or 1))):
                        attempts = 0
                        entity = None
                        made = False
                        while attempts <= max(0, int(args.retry_on_dup or 0)):
                            attempts += 1
                            salt = f"{_time.time_ns()%1_000_000_000}-{idx}-{rep}-{attempts}"
                            inst2 = (
                                instruction
                                + f"\nPlease produce a different new candidate than any previous ones. "
                                  f"Do NOT repeat prior results. Random tag: {salt}. "
                                  f"Respond in English only."
                            )
                            try:
                                if getattr(args, "single_call", False):
                                    entity = data_generator.generate_entity_singlecall(inst2, rep=rep)
                                else:
                                    entity = data_generator.generate_entity(inst2, rep=rep)
                            except Exception:
                                logging.exception("Error generating entity")
                                append_jsonl(files["errors"], {
                                    "ts": _time.time(), "stage": "entity", "status": "fail",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep, "attempt": attempts,
                                    "error": "Error generating entity",
                                })
                                continue
                            if entity is None:
                                continue
                            if args.lang == "en" and not args.allow_unicode and not is_ascii_entity(entity):
                                log_progress({
                                    "ts": _time.time(), "stage": "entity", "status": "non_english",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep, "attempt": attempts,
                                    "name": getattr(entity, "name", None),
                                })
                                logger.info("Non-English (non-ASCII) content detected, retrying if possible")
                                if attempts <= max(0, int(args.retry_on_dup or 0)):
                                    continue
                                else:
                                    break
                            # Global seen-name check
                            key_name = (getattr(entity, "name", "") or "").strip().lower()
                            if key_name and key_name in all_seen_names:
                                log_progress({
                                    "ts": _time.time(), "stage": "entity", "status": "dup_name_global",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep, "attempt": attempts, "name": key_name,
                                })
                                if attempts <= max(0, int(args.retry_on_dup or 0)):
                                    continue
                                else:
                                    break
                            # Optional per-name soft cap
                            if int(getattr(args, "max_repeats_per_name", -1)) >= 0:
                                if name_counts[key_name] >= int(args.max_repeats_per_name):
                                    log_progress({
                                        "ts": _time.time(), "stage": "entity", "status": "dup_name_budget",
                                        "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                        "rep": rep, "attempt": attempts, "name": key_name,
                                    })
                                    if attempts <= max(0, int(args.retry_on_dup or 0)):
                                        continue
                                    else:
                                        break
                            try:
                                k = _key_from_entity(entity)
                            except Exception:
                                k = ""
                            if k and k in seen_keys:
                                logger.info("Duplicate detected (key-hash head=%s), skip & maybe retry", k[:80])
                                log_progress({
                                    "ts": _time.time(), "stage": "entity", "status": "dup",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep, "attempt": attempts,
                                    "name": getattr(entity, "name", None),
                                })
                                if attempts <= max(0, int(args.retry_on_dup or 0)):
                                    continue
                                else:
                                    break
                            if k:
                                seen_keys.add(k)
                            # Same-name near-duplicate check (3-gram Jaccard)
                            if key_name and data_generator.near_dup_same_name(entity, key_name):
                                log_progress({
                                    "ts": _time.time(), "stage": "entity", "status": "near_dup",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep, "attempt": attempts, "name": getattr(entity, "name", None),
                                })
                                if attempts <= max(0, int(args.retry_on_dup or 0)):
                                    continue
                                else:
                                    break
                            save_entity(entity, raw_output_file)
                            # add to seen-name registries (run + global)
                            try:
                                if key_name:
                                    if key_name not in all_seen_names:
                                        all_seen_names.add(key_name)
                                    if key_name not in run_seen_names:
                                        run_seen_names.add(key_name)
                                        pending_seen_run.append(key_name)
                                    if key_name not in global_seen_names:
                                        global_seen_names.add(key_name)
                                        pending_seen_global.append(key_name)
                                    if (len(pending_seen_run) + len(pending_seen_global)) >= flush_threshold:
                                        flush_seen_batch()
                            except Exception:
                                pass
                            entity_list.append(entity)
                            new_entities.append(entity)
                            # Tally motifs for Phase-2 suppression window
                            try:
                                def _tally_phrases(text: str) -> None:
                                    low = (text or "").lower()
                                    # manage sliding window counts
                                    # we approximate by pushing hits; if window is full, pop left and decrement
                                    for p in data_generator.ban_candidates:
                                        if p in low:
                                            if len(data_generator._phrase_window) == data_generator._phrase_window.maxlen:
                                                old = data_generator._phrase_window.popleft()
                                                data_generator._phrase_counter[old] = max(0, data_generator._phrase_counter.get(old, 0) - 1)
                                            data_generator._phrase_window.append(p)
                                            data_generator._phrase_counter[p] = data_generator._phrase_counter.get(p, 0) + 1
                                _tally_phrases(" ".join([
                                    getattr(entity, "description", ""),
                                    getattr(entity, "objectives", ""),
                                    getattr(entity, "purpose", ""),
                                ]))
                                if int(getattr(args, "max_repeats_per_name", -1)) >= 0:
                                    name_counts[key_name] += 1
                            except Exception:
                                pass
                            log_progress({
                                "ts": _time.time(), "stage": "entity", "status": "ok",
                                "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                "rep": rep, "attempt": attempts,
                                "name": getattr(entity, "name", None),
                            })
                            logger.info(
                                "Entity OK idx=%s rep=%s attempt=%s name=%s",
                                idx, rep, attempts, getattr(entity, "name", "<unknown>")
                            )
                            log_progress({
                                "ts": _time.time(), "stage": "progress", "status": "instruction_advance",
                                "run_id": args.run_id, "shard": args.shard_name, "instruction_index": idx + 1,
                            })
                            made = True
                            break
                        if not made:
                            log_progress({
                                "ts": _time.time(), "stage": "entity", "status": "exhausted",
                                "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                "rep": rep,
                            })
                            continue
                        if args.generate_related_people:
                            if entity is None:
                                continue
                            try:
                                response = data_generator.generate_related_data(entity)
                            except Exception:
                                logging.exception("Error generating related entity")
                                append_jsonl(files["errors"], {
                                    "ts": _time.time(), "stage": "related", "status": "fail",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep,
                                    "name": getattr(entity, "name", None),
                                    "error": "Error generating related entity",
                                })
                                continue
                            if response is None:
                                continue
                            # Sanitize typographic punctuation for fair ASCII validation
                            try:
                                response = sanitize_entity(response)
                            except Exception:
                                pass
                            if args.lang == "en" and not args.allow_unicode:
                                if not is_ascii_entity(response):
                                    log_progress({
                                        "ts": _time.time(), "stage": "related", "status": "non_english",
                                        "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                        "rep": rep, "name": getattr(response, "name", None),
                                    })
                                    response = None
                            if response is None:
                                continue
                            rk = ""
                            try:
                                rk = _key_from_entity(response)
                            except Exception:
                                rk = ""
                            if rk and rk in seen_keys:
                                log_progress({
                                    "ts": _time.time(), "stage": "related", "status": "dup_related",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep, "name": getattr(response, "name", None),
                                })
                            else:
                                if rk:
                                    seen_keys.add(rk)
                                save_entity(response, raw_output_file)
                                entity_list.append(response)
                                new_entities.append(response)
                                log_progress({
                                    "ts": _time.time(), "stage": "related", "status": "ok",
                                    "run_id": args.run_id, "shard": args.shard_name, "idx": idx,
                                    "rep": rep,
                                    "name": getattr(response, "name", None),
                                })
                    # Update the progress file less frequently for performance
                    if ((idx + 1) % int(getattr(args, "progress_every", 100) or 100) == 0) or ((idx + 1) == len(total_instructions)):
                        try:
                            with open(progress_file, "w", encoding="utf-8") as f:
                                json.dump({"instruction_index": idx + 1}, f)
                        except Exception:
                            logging.exception("Failed to update progress file.")

                    # Heartbeat (throttled)
                    if ((idx + 1) % max(1, int(args.heartbeat_every or 50)) == 0) or ((idx + 1) == len(total_instructions)):
                        append_jsonl(files["heartbeat"], {
                            "ts": _time.time(), "run_id": args.run_id, "shard": args.shard_name,
                            "stage": "entity", "idx": idx + 1
                        })
        else:
            logging.info("All instructions already processed; no new entities to generate.")
    finally:
        flush_seen_batch(force=True)
        flush_progress()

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
    if ((not args.disable_stage3) or getattr(args, "enable_stage3", False)) and new_entities:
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
    elif args.disable_stage3 and not getattr(args, "enable_stage3", False):
        logging.info("Stage 3 disabled by --disable_stage3")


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