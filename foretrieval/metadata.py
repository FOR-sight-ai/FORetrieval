from __future__ import annotations

import os
import json
import mimetypes
from datetime import datetime, timezone

from pathlib import Path
from typing import Any, Callable, Dict, Optional, List, Literal, Union

from pydantic import BaseModel, Field, create_model
import asyncio

# PydanticAI – core
from pydantic_ai import Agent

# OpenAI / OpenRouter / Ollama (OpenAI-compatible API)
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider

# Mistral (native PydanticAI client)
try:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

    _MISTRAL_AVAILABLE = True
except Exception:
    _MISTRAL_AVAILABLE = False

# Language & file parsers (optional)
try:
    from langdetect import detect as lang_detect, DetectorFactory

    DetectorFactory.seed = 0
except Exception:
    lang_detect = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    import docx
except Exception:
    docx = None

try:
    from pptx import Presentation
except Exception:
    Presentation = None

try:
    from PIL import Image
except Exception:
    Image = None


class AIMetadata(BaseModel):
    author: Optional[str] = Field(None)
    title: Optional[str] = Field(None)
    language: Optional[str] = Field(None)
    tags: List[str] = Field(default_factory=list)
    document_type: str
    short_description: str


# --- Extra (user-defined) LLM fields -----------------------------------------
_EXTRA_TYPE_MAP: Dict[str, type] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "bool": bool,
    "boolean": bool,
    "choice": str,
}


def _extra_field_type(spec: Dict[str, Any]) -> Any:
    t = spec.get("type", "str")
    if isinstance(t, type):
        base: Any = t
    elif str(t).lower() == "choice" and spec.get("choices"):
        base = Literal[tuple(spec["choices"])]  # type: ignore[valid-type]
    else:
        base = _EXTRA_TYPE_MAP.get(str(t).lower())
        if base is None:
            raise ValueError(f"Unknown extra-field type: {t!r}")
    return List[base] if spec.get("allow_multiple") else base


def _build_output_model(llm_specs: Optional[Dict[str, Dict[str, Any]]]):
    """AIMetadata, extended with one optional field per LLM extra field."""
    if not llm_specs:
        return AIMetadata
    fields: Dict[str, Any] = {}
    for name, spec in llm_specs.items():
        fields[name] = (
            Optional[_extra_field_type(spec)],
            Field(None, description=spec.get("description_prompt") or ""),
        )
    return create_model("AIMetadataExtra", __base__=AIMetadata, **fields)


def _extra_fields_prompt(llm_specs: Optional[Dict[str, Dict[str, Any]]]) -> str:
    if not llm_specs:
        return ""
    lines = [
        "\n\n### EXTRA FIELDS TO EXTRACT",
        "Also fill the following fields. Use null when the information is not "
        "explicitly present in the document; never guess.",
    ]
    for name, spec in llm_specs.items():
        desc = spec.get("description_prompt") or "(no description)"
        extra = []
        if spec.get("allow_multiple"):
            extra.append("list of values allowed")
        if spec.get("choices"):
            extra.append(f"one of: {list(spec['choices'])}")
        suffix = f" [{'; '.join(extra)}]" if extra else ""
        lines.append(f"- {name}: {desc}{suffix}")
    return "\n".join(lines)


def _iso_utc(ts: float) -> str:
    return (
        datetime.fromtimestamp(ts, tz=timezone.utc).replace(microsecond=0).isoformat()
    )


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def _pdf_info(path: Path) -> Dict[str, Union[int, str, None]]:
    out: Dict[str, Union[int, str, None]] = {
        "page_count": None,
        "author": None,
        "title": None,
        "text_preview": "",
    }
    if not PdfReader:
        return out
    try:
        r = PdfReader(str(path))
        out["page_count"] = len(r.pages)
        meta = r.metadata or {}
        out["author"] = getattr(meta, "author", None) or meta.get("/Author")
        out["title"] = getattr(meta, "title", None) or meta.get("/Title")
        chunks = []
        for i in range(min(3, len(r.pages))):
            try:
                chunks.append(r.pages[i].extract_text() or "")
            except Exception:
                pass
        out["text_preview"] = "\n".join(chunks).strip()
    except Exception:
        pass
    return out


def _docx_text(path: Path) -> str:
    if not docx:
        return ""
    try:
        d = docx.Document(str(path))
        return "\n".join(p.text for p in d.paragraphs if p.text).strip()
    except Exception:
        return ""


def _pptx_text(path: Path) -> str:
    if not Presentation:
        return ""
    try:
        prs = Presentation(str(path))
        t = []
        for s in prs.slides:
            for shp in s.shapes:
                if hasattr(shp, "text") and shp.text:
                    t.append(shp.text)
        return "\n".join(t).strip()
    except Exception:
        return ""


def _image_dims(path: Path):
    if not Image:
        return (None, None)
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return (None, None)


def _text_preview(path: Path, ext: str) -> str:
    ext = ext.lower()
    if ext == ".pdf":
        return _pdf_info(path)["text_preview"] or ""
    if ext in {".docx"}:
        return _docx_text(path)
    if ext in {".pptx", ".ppt"}:
        return _pptx_text(path)
    if ext in {".txt", ".md", ".csv", ".json", ".yaml", ".yml"}:
        try:
            return Path(path).read_text(encoding="utf-8", errors="ignore")[:10000]
        except Exception:
            return ""
    return ""


def _fallback_lang(text: str) -> Optional[str]:
    if not text or not text.strip() or not lang_detect:
        return None
    try:
        return lang_detect(text[:4000])
    except Exception:
        return None


AI_SYSTEM_PROMPT = (
    "You are a meticulous document analyst. "
    "Given raw text preview and basic file hints, you MUST output a compact, factual summary; "
    "infer document_type from common categories; infer language; "
    "return short, meaningful tags (3–8 max). "
    "Keep author/title null if unknown; avoid hallucinating."
)

AI_INSTRUCTIONS = (
    "Analyse the document preview and hints to produce strictly the fields of AIMetadata. "
    "Language should be a short code like 'fr' or 'en'. "
    "Document type: choose a concise label (e.g., 'technical note', 'scientific paper', 'accounting', 'contract', "
    "'manual', 'report', 'invoice', 'specification', 'slide deck'). "
    "Short description: 1–3 sentences. Keep it helpful and neutral. "
    "Tags: 3–8 short topic tags."
)


def _build_model_from_cfg(ai_cfg: Dict[str, Any]):
    """
    Dynamically builds a PydanticAI model according to the chosen provider.

    ai_cfg expects for example:
      {
        "provider": "openai" | "openrouter" | "mistral" | "mistralai" | "ollama",
        "api_key": "...",
        "base_url": "...",     # optional
        "name": "model-id"     # optional
      }
    """
    provider_raw = (ai_cfg.get("provider") or "openai").lower()
    name = ai_cfg.get("name")
    base_url = ai_cfg.get("base_url")
    api_key = ai_cfg.get("api_key")

    if provider_raw in ("mistral", "mistralai"):
        if not _MISTRAL_AVAILABLE:
            raise RuntimeError(
                "The 'mistral' provider is requested but the Mistral dependencies for pydantic-ai are not installed.\n"
                'Install: pip install "pydantic-ai-slim[mistral]"\n'
                'or: pip install "pydantic-ai[mistral]"'
            )
        api_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not name:
            name = "mistral-small-latest"

        # Do not pass base_url when it is not explicitly overridden — the
        # MistralProvider SDK derives the correct endpoint internally.
        # Passing "https://api.mistral.ai/v1" causes the SDK to produce
        # double-path URLs (e.g. /v1/v1/...) resulting in HTTP 404.
        provider_kwargs: dict = {"api_key": api_key}
        if base_url:
            provider_kwargs["base_url"] = base_url

        provider = MistralProvider(**provider_kwargs)
        return MistralModel(name, provider=provider)

    elif provider_raw == "openrouter":
        base_url = base_url or "https://openrouter.ai/api/v1"
        api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not name:
            # Important: namespace required by OpenRouter
            name = "mistralai/mistral-small-latest"
        provider = OpenAIProvider(api_key=api_key, base_url=base_url)
        return OpenAIModel(model_name=name, provider=provider)

    elif provider_raw == "ollama":
        # Ollama exposes an OpenAI-compatible API locally
        base_url = base_url or "http://localhost:11434/v1"
        api_key = api_key or os.getenv("OLLAMA_API_KEY") or "ollama"
        if not name:
            name = "llama3.1"  # adjust according to your local tags
        provider = OpenAIProvider(api_key=api_key, base_url=base_url)
        return OpenAIModel(model_name=name, provider=provider)

    elif provider_raw in ("openai", "openaiapi", "openai-api"):
        base_url = base_url or os.getenv(
            "OPENAI_BASE_URL"
        )  # generally None => api.openai.com
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not name:
            name = "gpt-4o-mini"
        provider = OpenAIProvider(api_key=api_key, base_url=base_url)
        return OpenAIModel(model_name=name, provider=provider)

    else:
        raise ValueError(f"Unknown provider: {provider_raw}")


def generate_index_description(
    doc_metadata: Dict[int, Dict[str, Any]],
    ai_cfg: Optional[Dict[str, Any]],
) -> str:
    """Generate a global description of an index from per-document AI metadata.

    Collects ``short_description`` fields from ``doc_metadata``, deduplicates
    them, then asks the LLM to write a concise corpus-level summary.  Returns
    an empty string when ``ai_cfg`` is ``None`` or no descriptions are available
    (caller should treat empty string as "no description").

    Args:
        doc_metadata: Mapping of doc_id → metadata dict (as stored in the index).
        ai_cfg: Same provider config dict used by ``ai_metadata_provider_factory``.
                Pass ``None`` to skip LLM generation.

    Returns:
        A 1–3 sentence corpus description, or ``""`` on failure / no AI config.
    """
    if not ai_cfg:
        return ""

    descriptions = [
        md["short_description"]
        for md in doc_metadata.values()
        if md.get("short_description")
    ]
    if not descriptions:
        return ""

    try:
        model = _build_model_from_cfg(ai_cfg)

        class IndexSummary(BaseModel):
            description: str = Field(
                description="1–3 sentence summary of the document corpus"
            )

        agent = Agent(
            model=model,
            instructions=(
                "You are a librarian. Given short descriptions of individual documents "
                "in a collection, write a concise 1–3 sentence summary that describes "
                "the overall corpus: its domain, topics, and document types."
            ),
            output_type=IndexSummary,
            model_settings={"temperature": 0, "tools": []},
        )

        doc_list = "\n".join(f"- {d}" for d in descriptions)
        user_prompt = (
            f"Here are the individual document descriptions ({len(descriptions)} documents):\n"
            f"{doc_list}\n\n"
            "Write a global description for this document collection."
        )

        try:
            result = agent.run_sync(user_prompt)
        except AttributeError:
            result = asyncio.run(agent.run_sync(user_prompt))

        return result.output.description or ""
    except Exception:
        return ""


def ai_metadata_provider_factory(
    ai_cfg: Optional[Dict[str, Any]],
) -> Callable[..., Dict[str, Any]]:
    """
    Returns a callable(Path, extra_fields=None) -> Dict complete metadata.
    - Without ai_cfg => provider 'no-LLM' (fills only the raw fields).
    - With ai_cfg => builds a PydanticAI Agent with the right model according to the provider,
                     instructions=AI_SYSTEM_PROMPT, output_type=AIMetadata (extended on the
                     fly with the ``extra_fields`` whose method is "llm").

    ``extra_fields`` is normally passed by ``build_metadata_list_for_dir``
    (only the LLM-driven subset).  Without an LLM, those fields are returned as
    ``None`` so the caller's ``if_none`` policy applies.
    """

    # ----- Without AI: just the "raw" fields -----
    if not ai_cfg:

        def _no_ai_provider(
            p: Path, extra_fields: Optional[Dict[str, Dict[str, Any]]] = None
        ) -> Dict[str, Any]:
            p = p.resolve()
            stat = p.stat()
            ext = p.suffix.lower()
            mime = _guess_mime(p)
            md: Dict[str, Any] = {
                "source_path": str(p),
                "stem": p.stem,
                "ext": ext,
                "mime": mime,
                "mtime": _iso_utc(stat.st_mtime),
                "page_count": None,
                "image_width": None,
                "image_height": None,
                "author": None,
                "title": None,
                "language": None,
                "tags": [],
                "document_type": "unknown",
                "short_description": "",
            }
            for name in extra_fields or {}:
                md[name] = None
            if ext == ".pdf":
                pdf_meta = _pdf_info(p)
                md["page_count"] = pdf_meta.get("page_count")
                if pdf_meta.get("author"):
                    md["author"] = str(pdf_meta["author"])
                if pdf_meta.get("title"):
                    md["title"] = str(pdf_meta["title"])
            if ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"}:
                w, h = _image_dims(p)
                md["image_width"], md["image_height"] = w, h
            return md

        return _no_ai_provider

    # ----- With AI: builds the model & PydanticAI agent -----
    model = _build_model_from_cfg(ai_cfg)

    # One agent per distinct set of extra fields (output schema differs).
    _agents: Dict[str, Agent] = {}

    def _get_agent(llm_specs: Optional[Dict[str, Dict[str, Any]]]) -> Agent:
        key = json.dumps(llm_specs or {}, sort_keys=True, default=str)
        if key not in _agents:
            # NB: PydanticAI canonical structure: instructions = system, output_type = Pydantic schema
            # Adding a "tools": [] parameter to avoid any tool-calling attempt if the backend doesn't support it
            _agents[key] = Agent(
                model=model,
                instructions=AI_SYSTEM_PROMPT,
                output_type=_build_output_model(llm_specs),
                model_settings={"temperature": 0, "tools": []},
            )
        return _agents[key]

    def _provider(
        p: Path, extra_fields: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        p = p.resolve()
        stat = p.stat()
        ext = p.suffix.lower()
        mime = _guess_mime(p)
        llm_specs = extra_fields or {}

        md: Dict[str, Any] = {
            "source_path": str(p),
            "stem": p.stem,
            "ext": ext,
            "mime": mime,
            "mtime": _iso_utc(stat.st_mtime),
            "page_count": None,
            "image_width": None,
            "image_height": None,
            "author": None,
            "title": None,
            "language": None,
            "tags": [],
            "document_type": "unknown",
            "short_description": "",
        }

        if ext == ".pdf":
            pdf_meta = _pdf_info(p)
            md["page_count"] = pdf_meta.get("page_count")
            if pdf_meta.get("author"):
                md["author"] = str(pdf_meta["author"])
            if pdf_meta.get("title"):
                md["title"] = str(pdf_meta["title"])

        if ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"}:
            w, h = _image_dims(p)
            md["image_width"], md["image_height"] = w, h

        preview = _text_preview(p, ext)
        lang_hint = _fallback_lang(preview) if preview else None

        # User context (passed in the run prompt)
        ctx = {
            "file_name": p.name,
            "mime": mime,
            "ext": ext,
            "pdf_author_hint": md.get("author"),
            "pdf_title_hint": md.get("title"),
            "detected_lang_hint": lang_hint,
            "text_preview": (preview[:12000] if preview else ""),
        }
        user_prompt = (
            AI_INSTRUCTIONS
            + _extra_fields_prompt(llm_specs)
            + "\n\n### CONTEXT (JSON)\n"
            + json.dumps(ctx, ensure_ascii=False)
            + "\n\n### OUTPUT FORMAT\n"
            + "Respond strictly with the required fields; do not invent author/title if unknown."
        )

        agent = _get_agent(llm_specs)

        # ✅ PydanticAI canonical API: run(prompt) -> result.output (typed output_type)
        try:
            result = agent.run_sync(
                user_prompt
            )  # pydantic-ai >= 0.0.15 (depending on versions)
        except AttributeError:
            result = asyncio.run(agent.run_sync(user_prompt))  # universal fallback

        ai = result.output

        # Field merging
        if ai.author:
            md["author"] = ai.author
        if ai.title:
            md["title"] = ai.title
        md["language"] = ai.language or lang_hint
        md["tags"] = ai.tags or []
        md["document_type"] = ai.document_type
        md["short_description"] = ai.short_description
        for name in llm_specs:
            md[name] = getattr(ai, name, None)
        return md

    return _provider
