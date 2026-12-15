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
# "extra_fields" specs (LLM-extracted, declared) + global / local scripts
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
    """Check the declared (LLM-extracted) fields.

    Script-generated fields are *not* declared here: they come from
    ``global_script`` / ``local_script`` and are appended as they are returned.
    """
    for name, spec in extra_fields.items():
        method = spec.get("method", "llm")
        if method != "llm":
            raise ValueError(
                f"Extra field {name!r}: only method='llm' fields are declared in "
                f"extra_fields (got {method!r}). Script-generated fields need no "
                "declaration: return them from global_script / local_script."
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


# ---------------------------------------------------------------------------
# Scripts
# ---------------------------------------------------------------------------
def _clean_script_dict(res: Any, origin: str) -> Dict[str, Any]:
    """Return ``res`` if it is a dict with str keys; otherwise warn and drop."""
    if res is None:
        return {}
    if not isinstance(res, dict):
        warnings.warn(
            f"{origin} returned {type(res).__name__} instead of a dict: ignored.",
            stacklevel=3,
        )
        return {}
    out: Dict[str, Any] = {}
    for k, v in res.items():
        if isinstance(k, str) and k:
            out[k] = v
        else:
            warnings.warn(
                f"{origin}: ignoring metadata key {k!r} (must be a non-empty str).",
                stacklevel=3,
            )
    return out


def _call_local_script(script: Callable, path: Path, md: Dict[str, Any]) -> Dict[str, Any]:
    """Run a local script: ``script(path)`` or ``script(path, metadata)``.

    A failing script (exception) or a wrong return format only skips the
    scripted metadata of that file (with a warning); it does not abort the
    whole indexation.
    """
    try:
        params = [
            p
            for p in inspect.signature(script).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        takes_md = len(params) >= 2
    except (TypeError, ValueError):
        takes_md = False
    try:
        res = script(path, dict(md)) if takes_md else script(path)
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"local_script failed on {path}: {e!r}", stacklevel=3)
        return {}
    return _clean_script_dict(res, f"local_script({path.name})")


def _normalize_global_result(
    res: Any, input_dir: Path
) -> List[Tuple[Path, Dict[str, Any]]]:
    """Normalise the global script's output to ``[(resolved_root, metadata), ...]``.

    Accepted shapes::

        [{"root": "2024/affaire_12", "metadata": {"Client": "X", ...}}, ...]
        {"2024/affaire_12": {"Client": "X", ...}, ...}      # root -> metadata
        {"root": "2024/affaire_12", "metadata": {...}}      # a single set

    ``root`` may be absolute or relative to ``input_dir`` (``"."`` / ``""`` =
    ``input_dir`` itself).  Malformed entries are skipped with a warning.
    """
    if res is None:
        return []

    entries: List[Tuple[Any, Any]] = []
    if isinstance(res, dict):
        if "root" in res and isinstance(res.get("metadata"), dict):
            entries.append((res["root"], res["metadata"]))
        else:
            entries.extend(res.items())
    elif isinstance(res, (list, tuple)):
        for item in res:
            if isinstance(item, dict) and "root" in item and isinstance(item.get("metadata"), dict):
                entries.append((item["root"], item["metadata"]))
            else:
                warnings.warn(
                    f"global_script: ignoring malformed entry {item!r} "
                    "(expected {'root': ..., 'metadata': {...}}).",
                    stacklevel=3,
                )
    else:
        warnings.warn(
            f"global_script returned {type(res).__name__}: ignored "
            "(expected a list of {'root', 'metadata'} or a {root: metadata} dict).",
            stacklevel=3,
        )
        return []

    base = input_dir.resolve()
    out: List[Tuple[Path, Dict[str, Any]]] = []
    for root, md in entries:
        if not isinstance(root, (str, Path)) or not isinstance(md, dict):
            warnings.warn(
                f"global_script: ignoring entry root={root!r} (bad root or metadata).",
                stacklevel=3,
            )
            continue
        r = Path(root)
        r = (r if r.is_absolute() else base / r).resolve()
        md = _clean_script_dict(md, f"global_script(root={root})")
        if md:
            out.append((r, md))
    return out


def _global_metadata_for(
    path: Path, global_sets: List[Tuple[Path, Dict[str, Any]]]
) -> Dict[str, Any]:
    """Merge the global sets whose root contains ``path`` (deepest root wins)."""
    p = path.resolve()
    hits = [(r, md) for r, md in global_sets if r == p or r in p.parents]
    hits.sort(key=lambda t: len(t[0].parts))  # shallow first -> deep overrides
    merged: Dict[str, Any] = {}
    for _, md in hits:
        merged.update(md)
    return merged


def build_metadata_list_for_dir(
    input_dir: Path,
    provider: Callable[..., Dict[str, Any]],
    metadata_cls: Type[DocMetadata] = DocMetadata,
    extra_fields: Optional[Dict[str, ExtraFieldSpec]] = None,
    global_script: Optional[Callable[[Path], Any]] = None,
    local_script: Optional[Callable[..., Dict[str, Any]]] = None,
) -> List[Optional[DocMetadata]]:
    """Build a metadata list aligned with ``ColPaliModel.index()``'s file ordering.

    ``index()`` enumerates all files recursively using::

        sorted((p for p in input_dir.rglob("*") if p.is_file()),
               key=lambda p: p.relative_to(input_dir))

    This function mirrors that enumeration exactly so that ``metadata[i]``
    corresponds to the ``i``-th file visited by ``index()``.  Sub-directories
    are **not** represented in the list (``index()`` skips them).

    Metadata for a file is assembled in this order (later wins)::

        provider (base fields + LLM)  <  global_script  <  local_script

    Args:
        input_dir: Root directory whose file tree will be enumerated.
        provider: Callable ``(Path, [extra_fields=...]) -> dict`` returning a
            metadata dict compatible with ``metadata_cls``, or ``None``/empty
            dict when no metadata is available for that file (such files get
            ``None`` and no script is run for them).  If it accepts an
            ``extra_fields`` keyword (as the providers from
            ``ai_metadata_provider_factory`` do), the declared fields are
            passed so the LLM can extract them.
        metadata_cls: Metadata model to instantiate.  When left to the default
            and ``extra_fields`` is given, a typed subclass is generated
            automatically.  Script-generated keys need no declaration:
            ``DocMetadata`` keeps unknown keys (``extra="allow"``).
        extra_fields: ``{name: spec}`` of the **LLM-extracted** fields only.
            Spec keys: ``type`` (``"str" | "int" | "float" | "bool" |
            "choice"`` or a Python type; ``"choice"`` may carry
            ``"choices": [...]``), ``description_prompt``, ``allow_multiple``,
            ``if_none`` (``"use default"`` | ``"raise"`` | anything else =
            keep ``None``; ``"use default"`` is assumed when ``default`` is
            given) and ``default``.  ``method`` is optional (``"llm"``).
        global_script: ``global_script(input_dir) -> ...``, run **once** before
            the files are processed.  It returns several sets of metadata,
            each tied to a root folder; a set applies to every file under that
            root.  Accepted return shapes::

                [{"root": "affaire_12", "metadata": {"Client": "X"}}, ...]
                {"affaire_12": {"Client": "X"}, ...}

            ``root`` is absolute or relative to ``input_dir``.  When several
            roots contain a file, the deepest one overrides the others.
            Malformed entries are skipped with a warning; an exception in the
            script itself propagates (it runs once, at the start).
        local_script: ``local_script(path) -> dict`` or
            ``local_script(path, metadata) -> dict`` (``metadata`` = the dict
            built so far, including global values), run on every file.  The
            returned dict is merged last.  A wrong return format or an
            exception skips that file's scripted metadata, with a warning.

    Returns:
        A list with one entry per file found by recursive ``rglob``, in the
        same order used by ``ColPaliModel.index()``.  Each entry is either a
        ``metadata_cls`` instance or ``None`` when the provider returns nothing.
    """
    input_dir = Path(input_dir)
    extra_fields = extra_fields or {}
    if extra_fields:
        validate_extra_fields(extra_fields)
        if metadata_cls is DocMetadata:
            metadata_cls, _ = make_metadata_models(
                extra_fields_to_custom_fields(extra_fields)
            )

    pass_extra = bool(extra_fields) and _accepts_kwarg(provider, "extra_fields")
    if extra_fields and not pass_extra:
        warnings.warn(
            "provider does not accept an `extra_fields` argument: "
            f"fields {list(extra_fields)} will fall back to their if_none policy.",
            stacklevel=2,
        )

    # Global script: runs once, before any file is processed.
    global_sets: List[Tuple[Path, Dict[str, Any]]] = []
    if global_script is not None:
        global_sets = _normalize_global_result(global_script(input_dir), input_dir)
    used_roots: set = set()

    items = sorted(
        (p for p in input_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(input_dir),
    )
    md_list: List[Optional[DocMetadata]] = []
    for p in items:
        raw = provider(p, extra_fields=extra_fields) if pass_extra else provider(p)
        if not raw:
            md_list.append(None)
            continue
        raw = dict(raw)

        # 1) global metadata (folder-based), 2) local metadata (per file)
        if global_sets:
            raw.update(_global_metadata_for(p, global_sets))
            pr = p.resolve()
            used_roots.update(r for r, _ in global_sets if r == pr or r in pr.parents)
        if local_script is not None:
            raw.update(_call_local_script(local_script, p, raw))

        # if_none policy / list coercion for the declared (LLM) fields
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

    unused = [str(r) for r, _ in global_sets if r not in used_roots]
    if unused:
        warnings.warn(
            f"global_script: these roots matched no indexed file: {unused}",
            stacklevel=2,
        )
    return md_list