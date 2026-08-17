from __future__ import annotations

import re
from dataclasses import dataclass, field

from .glossary import matching_expansions, sanitize_glossary


CONSTRAINT_GROUPS = (
    ("same", "different"),
    ("trusted", "untrusted"),
    ("lbo", "home-routed"),
    ("roaming", "non-roaming"),
    ("uplink", "downlink"),
    ("initial", "emergency"),
    ("mandatory", "optional"),
    ("network-initiated", "ue-initiated"),
)


def _contains_term(text: str, term: str) -> bool:
    normalized = re.sub(r"[\u2010-\u2015]", "-", text.lower())
    pattern = re.escape(term).replace(r"\-", r"[-\s]")
    return bool(re.search(rf"(?<![\w-]){pattern}(?![\w-])", normalized))


def classify_query(query: str) -> str:
    if re.search(r"\b(compare|comparison|differences?|different\s+from|versus|vs\.?|across\s+releases?)\b", query, re.I):
        return "comparison"
    if re.search(r"\b(architecture|architectural|diagram|figure)\b", query, re.I):
        return "architecture"
    if re.search(r"\b(what are|list|enumerate|identify all|reference points?|interfaces?)\b", query, re.I):
        return "list"
    if re.search(r"\b(how\s+(?:does|do|is|are|can|should)|procedure|steps?|sequence|flow|message starts?|message follows?)\b", query, re.I):
        return "procedure"
    if definition_target(query) is not None:
        return "definition"
    return "fact"


DEFINITION_PATTERNS = (
    re.compile(r"^\s*(?:please\s+)?(?:what\s+is|what['\u2019]s|define|explain|definition\s+of|meaning\s+of)\s+(?:an?\s+|the\s+)?(.+?)\s*[?.!]*$", re.I),
    re.compile(r"^\s*(?:please\s+)?what\s+does\s+(.+?)\s+mean(?:\s+(?:in|for)\s+(?:the\s+)?5\s*g(?:\s+system)?)?\s*[?.!]*$", re.I),
    re.compile(r"^\s*(.+?)\s+definition\s*[?.!]*$", re.I),
)

# User-facing short forms that map to a formally defined 3GPP term. Keep this
# separate from the document-derived acronym glossary: aliases normalize query
# intent, while glossary entries must remain faithful to the source table.
DEFINITION_ALIASES = {
    "5g": "5g system",
    "5 g": "5g system",
    "5gs": "5g system",
}


ARCHITECTURE_VARIANT_RE = re.compile(
    r"\b(?:applying|concurrent(?:ly)?|multiple\s+pdu|single\s+pdu|"
    r"local\s+and\s+central|network\s+exposure\s+function|nef|"
    r"interworking|epc|e[-\s]utran|non[-\s]3gpp\s+access|"
    r"lbo|local\s+breakout|home[-\s]routed|trusted\s+non[-\s]3gpp|"
    r"untrusted\s+non[-\s]3gpp|same\s+plmn|different\s+plmn)\b",
    re.I,
)

BARE_FIGURE_RE = re.compile(r"^\s*Figure\s+[A-Z]?\d+(?:\.\d+)*(?:-\d+)?\s*:", re.I)
SPECIAL_SCOPE_PATTERNS = (
    re.compile(r"\b(?:trusted|untrusted)\s+non[-\s]3gpp\b", re.I),
    re.compile(r"\bnon[-\s]3gpp\s+access\b", re.I),
    re.compile(r"\b(?:lbo|local\s+breakout)\b", re.I),
    re.compile(r"\bhome[-\s]routed\b", re.I),
    re.compile(r"\bemergency\b", re.I),
    re.compile(r"\b(?:amf\s+re[-\s]?allocation|re[-\s]?allocation)\b", re.I),
    re.compile(r"\babnormal cases?\b", re.I),
    re.compile(r"\b(?:not accepted|reject(?:ed|ion)?|lower layer failure)\b", re.I),
    re.compile(r"\binterworking\b|\bepc\b", re.I),
    re.compile(r"\bi[-\s]?smf\b", re.I),
    re.compile(r"\bsms over nas\b", re.I),
    re.compile(r"\b5g lan[-\s]type\b", re.I),
    re.compile(r"\bsnpn\b", re.I),
    re.compile(r"\bconcurrent access\b|\blocal and central data networks?\b", re.I),
    re.compile(r"\bwireline access\b", re.I),
    re.compile(r"\bhandover\b", re.I),
)

# Variants nested below a general NAS procedure often contain the same query
# words as the parent clause. Without an explicit scope signal, semantic
# ranking tends to promote these narrow branches above the procedure overview.
PROCEDURE_VARIANT_PATTERNS = (
    re.compile(r"\bmobility\s+and\s+periodic\s+registration\s+update\b", re.I),
    re.compile(r"\bperiodic\s+registration\s+update\b", re.I),
    re.compile(r"\b5gmm\s+common\s+procedure\b", re.I),
    re.compile(r"\bauthentication\s+procedure\b", re.I),
)


def is_broad_architecture_query(query: str) -> bool:
    """Return whether an architecture question asks for the base architecture.

    Roaming/non-roaming identifies the architecture family and is still broad;
    deployment variants such as LBO, concurrent data networks, or a particular
    access family are narrow scenarios.
    """
    if not re.search(r"\b(?:architecture|architectural|diagram|figure)\b", query, re.I):
        return False
    hard_constraints = set(query_constraints(query)) - {"roaming", "non-roaming"}
    return not hard_constraints and not ARCHITECTURE_VARIANT_RE.search(query)


def is_broad_procedure_query(query: str) -> bool:
    if classify_query(query) != "procedure":
        return False
    if re.search(r"\b(?:which|what)\s+message\s+(?:starts?|initiates?|begins?)\b", query, re.I):
        return False
    return not any(pattern.search(query) for pattern in SPECIAL_SCOPE_PATTERNS)


def evidence_scope_adjustment(
    query: str,
    text: str,
    section_title: str = "",
    element_type: str = "text",
    intent: str = "fact",
) -> float:
    """Prefer base normative evidence over unrequested variants and metadata."""
    focused = f"{section_title} {text[:500]}".strip()
    score = 0.0
    asks_qualification = bool(re.search(
        r"\b(?:note|exception|limitation|abnormal|failure|reject|not accepted)\b",
        query,
        re.I,
    ))
    if re.match(r"^\s*NOTE\b", text, re.I) and not asks_qualification:
        score -= 0.45
    if BARE_FIGURE_RE.match(text):
        score -= 0.38
    elif element_type == "figure":
        score -= 0.08
    unmatched_scopes = sum(
        1 for pattern in SPECIAL_SCOPE_PATTERNS
        if pattern.search(focused) and not pattern.search(query)
    )
    score -= min(0.65, 0.28 * unmatched_scopes)
    if intent == "procedure":
        base_initiation = (
            section_title.strip().lower() == "general"
            and bool(re.search(r"\bprocedure is (?:always )?initiated by the UE\b", text, re.I))
        )
        unmatched_variants = sum(
            1 for pattern in PROCEDURE_VARIANT_PATTERNS
            if pattern.search(focused) and not pattern.search(query)
        )
        score -= min(0.48, 0.24 * unmatched_variants)
        if section_title.strip().lower() == "general":
            score += 0.12
        if base_initiation:
            # An overview may enumerate its child variants in the same
            # paragraph. Its explicit base rule remains primary evidence.
            score = max(score, 0.12)
    return max(-0.75, min(0.12, score))


def architecture_scope_adjustment(
    query: str,
    text: str,
    section_title: str = "",
    element_type: str = "text",
) -> float:
    """Score base-overview evidence above unrequested architecture variants."""
    combined = f"{section_title} {text}".strip()
    score = 0.0
    if re.match(r"^\s*NOTE\b", text, re.I):
        # Notes are supporting qualifications, never the primary response to a
        # broad architecture request. Keep the penalty dominant even when the
        # enclosing section title is an exact match.
        score -= 0.90
    if not is_broad_architecture_query(query):
        return score
    unrequested = ARCHITECTURE_VARIANT_RE.findall(combined)
    score -= min(1.20, 0.75 * len(unrequested))
    if re.search(r"\breference architecture\b", combined, re.I):
        score += 0.35
    if re.search(r"\bvarious network functions interact\b", combined, re.I):
        score += 0.20
    if re.search(r"\bservice[-\s]based interfaces?\b", combined, re.I):
        score += 0.15
    if element_type == "figure" and re.search(
        r"^\s*Figure\s+[A-Z]?\d+(?:\.\d+)*-[12](?:\D|$)", text, re.I
    ):
        # In 3GPP architecture clauses the first diagrams are conventionally
        # the base service/reference-point views; later figures add variants.
        score += 0.10
    return score


def architecture_query_facets(query: str) -> list[str]:
    """Create deterministic retrieval facets for a broad architecture query."""
    if not is_broad_architecture_query(query):
        return [query]
    topic = re.sub(
        r"\b(?:what|which|describe|explain|show|give|general|overview|is|are|the|"
        r"architecture|architectural|diagram|figure|of|for)\b",
        " ",
        query,
        flags=re.I,
    )
    topic = " ".join(topic.strip(" ?.!:").split()) or "5G system"
    return list(dict.fromkeys([
        query,
        f"{topic} reference architecture overview",
        f"{topic} architecture network functions control plane user plane",
        f"{topic} architecture reference points interfaces",
    ]))


def requires_cross_spec_evidence(query: str) -> bool:
    """Only require multiple specifications when the user explicitly asks for it."""
    return bool(re.search(
        r"\b(?:across|between|from)\s+(?:multiple\s+|different\s+)?"
        r"(?:3gpp\s+)?(?:specifications?|specs?|documents?)\b|"
        r"\bcross[-\s](?:specification|spec|document)\b|"
        r"\bend[-\s]to[-\s]end\b.*\b(?:procedure|flow|trace)\b",
        query,
        re.I,
    ))


def query_facets(query: str, intent: str, original: str | None = None) -> list[str]:
    """Build conservative, inspectable retrieval facets without an LLM."""
    if intent == "architecture":
        return architecture_query_facets(query)
    if intent == "definition":
        target = definition_target(original or query)
        return list(dict.fromkeys([query, f"{target}: definition"] if target else [query]))
    topic = re.sub(
        r"\b(?:what|which|how|are|is|does|do|describe|explain|show|give|list|"
        r"enumerate|identify|the|a|an|of|for|in|procedure|steps?|sequence|flow)\b",
        " ",
        query,
        flags=re.I,
    )
    topic = re.sub(
        r"\bend[-\s]to[-\s]end\b|"
        r"\b(?:across|between|from)\s+(?:multiple\s+|different\s+)?"
        r"(?:3gpp\s+)?(?:specifications?|specs?|documents?)\b",
        " ",
        topic,
        flags=re.I,
    )
    topic = " ".join(topic.strip(" ?.!:").split())
    if not topic:
        return [query]
    if intent == "procedure":
        if re.search(r"\bregistration\b", topic, re.I):
            return list(dict.fromkeys([
                query,
                f"{topic} procedure always initiated by UE REGISTRATION REQUEST initiation trigger request",
                f"{topic} network identification authentication security mode control intermediate sequence",
                f"{topic} REGISTRATION ACCEPT UE returns REGISTRATION COMPLETE AMF state 5GMM-REGISTERED outcome",
            ]))
        return list(dict.fromkeys([
            query,
            f"{topic} general procedure overview initiation trigger request",
            f"{topic} intermediate procedure sequence authentication security",
            f"{topic} accepted complete final response outcome",
        ]))
    if intent == "list":
        return list(dict.fromkeys([
            query,
            f"{topic} identifiers names defined items",
            f"{topic} descriptions functions relationships",
        ]))
    return [query]


def normalize_defined_term(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", value.lower()))


def definition_target(query: str) -> str | None:
    query = re.sub(r"^\s*(?:waht\s+is|what\s+si)\b", "what is", query, flags=re.I)
    if re.search(r"^\s*what(?:\s+is|['\u2019]s)\s+(?:specified|stated|said|required)\s+about\b", query, re.I):
        return None
    match = next((match for pattern in DEFINITION_PATTERNS if (match := pattern.match(query))), None)
    if not match:
        return None
    value = re.sub(r"\s+(?:in|for)\s+(?:the\s+)?5\s*g(?:\s+system)?\s*$", "", match.group(1), flags=re.I)
    value = re.sub(r"\s+(?:in|for)\s+rel(?:ease)?[- ]?\d+\s*$", "", value, flags=re.I)
    target = normalize_defined_term(value)
    if re.search(r"\b(?:procedure|steps?|flow|architecture|diagram)\b", target) and re.match(r"^\s*(?:please\s+)?(?:explain|what\s+is)\b", query, re.I):
        return None
    return DEFINITION_ALIASES.get(target, target)


def defined_term(text: str) -> str | None:
    match = re.match(r"^\s*([^:\t]{1,120})\s*(?::|\t)", text)
    return normalize_defined_term(match.group(1)) if match else None


def query_constraints(query: str) -> list[str]:
    return [term for group in CONSTRAINT_GROUPS for term in group if _contains_term(query, term)]


def constraint_alignment(query: str, text: str) -> tuple[float, bool]:
    required = query_constraints(query)
    if not required:
        return 1.0, False
    matched = [term for term in required if _contains_term(text, term)]
    contradiction = False
    for group in CONSTRAINT_GROUPS:
        wanted = [term for term in group if term in required]
        if wanted and not any(_contains_term(text, term) for term in wanted):
            alternatives = [term for term in group if term not in wanted]
            contradiction = contradiction or any(_contains_term(text, term) for term in alternatives)
    return len(matched) / len(required), contradiction


@dataclass(frozen=True)
class QueryPlan:
    original: str
    expanded: str
    release: int | None
    release_assumed: bool
    spec_number: str | None
    subqueries: list[str] = field(default_factory=list)
    intent: str = "fact"
    constraints: list[str] = field(default_factory=list)
    requested_releases: tuple[int, ...] = ()


class QueryUnderstanding:
    RELEASE_RE = re.compile(r"\b(?:rel(?:ease)?[.\- ]*)(\d{1,2})\b", re.I)
    SPEC_RE = re.compile(r"\b(?:TS|TR)\s*(\d{2}\.\d{3})\b", re.I)

    def __init__(
        self,
        glossary: dict[str, str],
        available_releases: set[int],
        available_pairs: set[tuple[str, int]] | None = None,
    ):
        self.glossary = sanitize_glossary(glossary)
        self.available_releases = available_releases
        self.available_pairs = available_pairs or set()

    def understand(self, query: str, default_latest: bool = True) -> QueryPlan:
        requested_releases = tuple(dict.fromkeys(int(value) for value in self.RELEASE_RE.findall(query)))
        unsupported = [value for value in requested_releases if value not in self.available_releases]
        if unsupported:
            raise ValueError(f"release {unsupported[0]} is not available in the corpus")
        spec_match = self.SPEC_RE.search(query)
        spec_number = spec_match.group(1) if spec_match else None
        releases_for_spec = {
            candidate_release for candidate_spec, candidate_release in self.available_pairs
            if candidate_spec == spec_number
        }
        if spec_number and self.available_pairs and not releases_for_spec:
            raise ValueError(f"specification {spec_number} is not available in the corpus")
        if spec_number and requested_releases and self.available_pairs:
            unavailable_pairs = [
                value for value in requested_releases
                if (spec_number, value) not in self.available_pairs
            ]
            if unavailable_pairs:
                raise ValueError(f"TS {spec_number} Release {unavailable_pairs[0]} is not available in the corpus")
        release = requested_releases[0] if len(requested_releases) == 1 else None
        assumed = False
        comparative = bool(re.search(r"\b(across|compare|difference|changed?|releases)\b", query, re.I))
        release_scope = releases_for_spec or self.available_releases
        if release is None and default_latest and release_scope and not comparative:
            release, assumed = max(release_scope), True
        expansions = [
            f"{acronym} ({meaning})"
            for acronym, meaning in matching_expansions(query, self.glossary).items()
        ]
        expanded = query + (" " + " ".join(expansions) if expansions else "")
        intent = classify_query(query)
        subqueries = query_facets(expanded, intent, original=query)
        between = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)(?:[?.!]|$)", query, re.I)
        if between:
            subqueries.extend([f"{expanded} {between.group(1).strip()}", f"{expanded} {between.group(2).strip()}"])
        return QueryPlan(
            query, expanded, release, assumed,
            spec_number,
            list(dict.fromkeys(subqueries)), intent, query_constraints(query), requested_releases,
        )
