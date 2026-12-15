import inspect
import warnings
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    Union,
    get_args,
    get_origin,
)
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

# A custom field spec can be:
#   - a type                      -> Optional[type], default None
#   - a (type, default) tuple     -> used as-is (default may be a Field(...))
CustomFieldSpec = Union[Any, Tuple[Any, Any]]

# "extra field" spec (user-facing dict, see ``build_metadata_list_for_dir``)
ExtraFieldSpec = Dict[str, Any]

_TYPE_MAP: Dict[str, type] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "bool": bool,
    "boolean": bool,
    "choice": str,
}


class DocMetadata(BaseModel):
    # extra="allow": unknown keys passed at construction are kept as-is
    # (untyped). Use make_metadata_models() if you want typed custom fields.
    model_config = ConfigDict(extra="allow")

    source_path: Optional[str] = None
    stem: Optional[str] = None
    ext: Optional[str] = None
    mime: Optional[str] = None
    mtime: Optional[datetime] = None
    page_count: Optional[int] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    author: Optional[str] = None
    title: Optional[str] = None
    language: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    document_type: Optional[str] = None
    short_description: Optional[str] = None

    # --- Useful Normalisations ---
    @field_validator("ext", mode="before")
    def _norm_ext(cls, v):
        if v is None:
            return v
        v = str(v).strip().lower()
        return v if v.startswith(".") else f".{v}"

    @field_validator("language", "author", "title", mode="before")
    def _norm_str(cls, v):
        return v.strip() if isinstance(v, str) else v

    @field_validator("tags", mode="before")
    def _norm_tags(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        return [str(t).strip().lower() for t in v]

    @field_validator("mtime", mode="before")
    def _parse_dt(cls, v):
        if v is None:
            return None
        if isinstance(v, datetime):
            return v
        # support 'Z'
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))

    def as_jsonable(self) -> Dict[str, Any]:
        # useful for export (datetime -> isoformat)
        d = self.model_dump()
        if d.get("mtime"):
            d["mtime"] = d["mtime"].isoformat()
        return d


class MetadataFilter(BaseModel):
    model_config = ConfigDict(extra="allow")  # allow other metadata keys if needed

    # simple values OR lists
    language: Optional[Union[str, List[str]]] = None
    ext: Optional[Union[str, List[str]]] = None
    tags: Optional[Union[str, List[str]]] = None
    document_type: Optional[Union[str, List[str]]] = None
    # operators on mtime (ISO)
    mtime: Optional[Dict[str, str]] = None  # ex: {">=":"2025-09-01T00:00:00Z"}
    # regex patterns: maps any metadata field name to a Python regex pattern.
    # Applied with re.search(..., re.IGNORECASE) — case-insensitive substring
    # match by default.  Use explicit (?-i) in the pattern to opt out.
    # Example: {"stem": "general", "title": "motor|pump"}
    regex: Optional[Dict[str, str]] = None

    # global logic
    logic: str = "AND"  # "AND" or "OR"

    @field_validator("ext", mode="before")
    def _norm_filter_ext(cls, v):
        def nx(s):
            s = s.strip().lower()
            return s if s.startswith(".") else f".{s}"

        if v is None:
            return v
        if isinstance(v, list):
            return [nx(x) for x in v]
        return nx(v)

    @field_validator("tags", mode="before")
    def _norm_filter_tags(cls, v):
        if v is None:
            return v
        if isinstance(v, str):
            v = [v]
        return [str(t).strip().lower() for t in v]


# ---------------------------------------------------------------------------
# Custom (typed) fields
# ---------------------------------------------------------------------------
def _filter_element_type(typ: Any) -> Any:
    """``Optional[List[X]]`` / ``List[X]`` -> ``X``; ``Optional[X]`` -> ``X``."""
    if get_origin(typ) is Union:
        args = [a for a in get_args(typ) if a is not type(None)]
        if len(args) == 1:
            typ = args[0]
    if get_origin(typ) is list:
        return get_args(typ)[0]
    return typ


def make_metadata_models(
    custom_fields: Optional[Dict[str, CustomFieldSpec]] = None,
    *,
    doc_name: str = "CustomDocMetadata",
    filter_name: str = "CustomMetadataFilter",
) -> Tuple[Type[DocMetadata], Type[MetadataFilter]]:
    """Build ``DocMetadata`` / ``MetadataFilter`` subclasses with extra typed fields.

    Args:
        custom_fields: Mapping ``field_name -> spec`` where ``spec`` is either
            a type (the field becomes ``Optional[type]`` with default ``None``)
            or a ``(type, default)`` tuple (used as-is, e.g.
            ``(List[str], Field(default_factory=list))``).
        doc_name: Class name of the generated metadata model.
        filter_name: Class name of the generated filter model.

    Returns:
        ``(MetadataCls, FilterCls)``. In the filter, each custom field accepts
        either a single value or a list of values of the element type (for a
        ``List[X]`` field the filter accepts ``X`` or ``List[X]``).
    """
    custom_fields = custom_fields or {}

    clashes = set(custom_fields) & (
        set(DocMetadata.model_fields) | {"regex", "logic"}
    )
    if clashes:
        raise ValueError(f"Custom fields clash with built-in fields: {sorted(clashes)}")

    doc_defs: Dict[str, Any] = {}
    filter_defs: Dict[str, Any] = {}
    for name, spec in custom_fields.items():
        if isinstance(spec, tuple) and len(spec) == 2:
            typ, default = spec
            doc_defs[name] = (typ, default)
        else:
            typ = spec
            doc_defs[name] = (Optional[typ], None)
        elem = _filter_element_type(typ)
        filter_defs[name] = (Optional[Union[elem, List[elem]]], None)

    meta_cls = create_model(doc_name, __base__=DocMetadata, **doc_defs)
    filter_cls = create_model(filter_name, __base__=MetadataFilter, **filter_defs)
    return meta_cls, filter_cls


# ---------------------------------------------------------------------------
# "extra_fields" specs (llm / script driven)
# ---------------------------------------------------------------------------
def _extra_python_type(spec: ExtraFieldSpec) -> Any:
    """Python type of an extra-field spec (handles choice / allow_multiple)."""
    t = spec.get("type", "str")
    if isinstance(t, type):
        base: Any = t
    elif str(t).lower() == "choice" and spec.get("choices"):
        base = Literal[tuple(spec["choices"])]  # type: ignore[valid-type]
    else:
        try:
            base = _TYPE_MAP[str(t).lower()]
        except KeyError:
            raise ValueError(
                f"Unknown extra-field type {t!r}; expected one of {sorted(_TYPE_MAP)}"
            )
    return List[base] if spec.get("allow_multiple") else base


def _default_policy(spec: ExtraFieldSpec) -> str:
    """'use default' | 'raise' | 'keep' (leave None)."""
    policy = spec.get("if_none")
    if policy is None:
        return "use default" if "default" in spec else "keep"
    p = str(policy).strip().lower()
    if p in {"use default", "use_default", "default"}:
        return "use default"
    if p in {"raise", "error"}:
        return "raise"
    return "keep"


def _default_value(spec: ExtraFieldSpec) -> Any:
    d = spec.get("default")
    if d is not None and spec.get("allow_multiple") and not isinstance(d, list):
        d = [d]
    return d


def validate_extra_fields(extra_fields: Dict[str, ExtraFieldSpec]) -> None:
    for name, spec in extra_fields.items():
        method = spec.get("method")
        if method not in {"llm", "script"}:
            raise ValueError(
                f"Extra field {name!r}: 'method' must be 'llm' or 'script', got {method!r}"
            )
        _extra_python_type(spec)  # raises on unknown type


def extra_fields_to_custom_fields(
    extra_fields: Dict[str, ExtraFieldSpec],
) -> Dict[str, CustomFieldSpec]:
    """Convert an ``extra_fields`` dict into ``make_metadata_models`` input."""
    out: Dict[str, CustomFieldSpec] = {}
    for name, spec in extra_fields.items():
        typ = _extra_python_type(spec)
        default = _default_value(spec) if _default_policy(spec) == "use default" else None
        out[name] = typ if default is None else (Optional[typ], default)
    return out


def _is_empty(v: Any) -> bool:
    return v is None or v == "" or v == []


def _accepts_kwarg(fn: Callable, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _call_script(script: Callable, path: Path, md: Dict[str, Any]) -> Dict[str, Any]:
    """Call ``script(path)`` or ``script(path, metadata)`` depending on its arity."""
    try:
        params = [
            p
            for p in inspect.signature(script).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        takes_md = len(params) >= 2
    except (TypeError, ValueError):
        takes_md = False
    res = script(path, dict(md)) if takes_md else script(path)
    if res is None:
        return {}
    if not isinstance(res, dict):
        raise TypeError(f"script must return a dict, got {type(res).__name__}")
    return res


def build_metadata_list_for_dir(
    input_dir: Path,
    provider: Callable[..., Dict[str, Any]],
    metadata_cls: Type[DocMetadata] = DocMetadata,
    extra_fields: Optional[Dict[str, ExtraFieldSpec]] = None,
    script: Optional[Callable[..., Dict[str, Any]]] = None,
) -> List[Optional[DocMetadata]]:
    """Build a metadata list aligned with ``ColPaliModel.index()``'s file ordering.

    ``index()`` enumerates all files recursively using::

        sorted((p for p in input_dir.rglob("*") if p.is_file()),
               key=lambda p: p.relative_to(input_dir))

    This function mirrors that enumeration exactly so that ``metadata[i]``
    corresponds to the ``i``-th file visited by ``index()``.  Sub-directories
    are **not** represented in the list (``index()`` skips them).

    Args:
        input_dir: Root directory whose file tree will be enumerated.
        provider: Callable ``(Path, [extra_fields=...]) -> dict`` returning a
            metadata dict compatible with ``metadata_cls``, or ``None``/empty
            dict when no metadata is available for that file.  If it accepts an
            ``extra_fields`` keyword (as the providers from
            ``ai_metadata_provider_factory`` do), the subset of fields with
            ``method == "llm"`` is passed so the LLM can extract them.
        metadata_cls: Metadata model to instantiate.  When left to the default
            and ``extra_fields`` is given, a typed subclass is generated
            automatically (see ``extra_fields_to_custom_fields``).
        extra_fields: ``{name: spec}`` describing additional metadata.  Spec keys:

            - ``type``: ``"str" | "int" | "float" | "bool" | "choice"``
              (or a Python type).  ``"choice"`` may carry ``"choices": [...]``.
            - ``method``: ``"llm"`` (extracted by the provider's LLM) or
              ``"script"`` (computed by ``script``).
            - ``description_prompt``: hint given to the LLM (llm fields).
            - ``allow_multiple``: value is a list.
            - ``if_none``: ``"use default"`` | ``"raise"`` | anything else /
              unset = keep ``None``.  If unset but ``default`` is present,
              ``"use default"`` is assumed.
            - ``default``: value used when ``if_none`` is ``"use default"``.
        script: ``script(path) -> dict`` or ``script(path, metadata) -> dict``.
            Called for every file; the returned dict is merged into the metadata
            dict (overriding existing keys).  Required if any extra field has
            ``method == "script"``.

    Returns:
        A list with one entry per file found by recursive ``rglob``, in the
        same order used by ``ColPaliModel.index()``.  Each entry is either a
        ``metadata_cls`` instance or ``None`` when the provider returns nothing.
    """
    extra_fields = extra_fields or {}
    if extra_fields:
        validate_extra_fields(extra_fields)
        if metadata_cls is DocMetadata:
            metadata_cls, _ = make_metadata_models(
                extra_fields_to_custom_fields(extra_fields)
            )

    llm_specs = {k: v for k, v in extra_fields.items() if v["method"] == "llm"}
    script_names = [k for k, v in extra_fields.items() if v["method"] == "script"]
    if script_names and script is None:
        raise ValueError(
            f"Extra fields {script_names} use method='script' but no `script` was given"
        )

    pass_extra = bool(llm_specs) and _accepts_kwarg(provider, "extra_fields")
    if llm_specs and not pass_extra:
        warnings.warn(
            "provider does not accept an `extra_fields` argument: "
            f"LLM fields {list(llm_specs)} will fall back to their if_none policy.",
            stacklevel=2,
        )

    items = sorted(
        (p for p in input_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(input_dir),
    )
    md_list: List[Optional[DocMetadata]] = []
    for p in items:
        raw = provider(p, extra_fields=llm_specs) if pass_extra else provider(p)
        if not raw:
            md_list.append(None)
            continue
        raw = dict(raw)

        # scripted parameters -> concatenated to the metadata dict
        if script is not None:
            raw.update(_call_script(script, p, raw))

        # if_none policy / list coercion
        for name, spec in extra_fields.items():
            val = raw.get(name)
            if _is_empty(val):
                policy = _default_policy(spec)
                if policy == "use default":
                    val = _default_value(spec)
                elif policy == "raise":
                    raise ValueError(f"{p}: no value found for extra field {name!r}")
                else:
                    val = None
            if val is not None and spec.get("allow_multiple") and not isinstance(val, list):
                val = [val]
            raw[name] = val

        md_list.append(metadata_cls(**raw))
    return md_list
