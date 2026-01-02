"""
Prompt Templates (PRODUCTION – SDXL HARDENED v2)
-----------------------------------------------
Centralized prompt construction for diffusion-based refinement.

Design goals:
- Single source of truth
- Deterministic prompt composition
- SDXL-friendly phrasing
- Physics-first (NO structure invention)
- Stable for IMG2IMG + large masks
"""

from typing import Optional, List


# ------------------------------------------------------------------
# Internal utilities
# ------------------------------------------------------------------

def _ascii_clean(text: str) -> str:
    """
    Removes invisible / non-ASCII characters that break SDXL tokenization.
    """
    return "".join(c for c in text if 32 <= ord(c) <= 126)


def _normalize(text: str) -> str:
    """
    Normalizes YAML-style prompts into SDXL-safe text.
    Preserves commas but removes runaway spacing.
    """
    text = _ascii_clean(text)
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text.strip(" ,")


def _dedupe(parts: List[str]) -> List[str]:
    """
    Removes duplicate prompt tokens while preserving order.
    """
    seen = set()
    out = []
    for p in parts:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def _clean(parts: List[str]) -> List[str]:
    """
    Cleans, normalizes, deduplicates.
    """
    normalized = []
    for p in parts:
        if p and isinstance(p, str):
            s = _normalize(p)
            if s:
                normalized.append(s)
    return _dedupe(normalized)


def _clamp_length(prompt: str, max_tokens: int = 240) -> str:
    """
    Soft clamp to prevent SDXL attention dilution.
    """
    tokens = prompt.split(",")
    if len(tokens) <= max_tokens:
        return prompt
    return ", ".join(tokens[:max_tokens])


# ------------------------------------------------------------------
# Positive Prompt Builder
# ------------------------------------------------------------------

def build_positive_prompt(
    base_prompt: str,
    fabric_type: Optional[str] = None,
    lighting: Optional[str] = None,
    quality_boost: bool = True
) -> str:
    """
    Builds the positive diffusion prompt.

    IMPORTANT:
    - Must NOT introduce structure
    - Must NOT describe anatomy changes
    - Must NOT override ControlNet geometry
    """

    if not isinstance(base_prompt, str) or not base_prompt.strip():
        raise ValueError("Positive base_prompt must be a non-empty string")

    prompt_parts = _clean([base_prompt])

    # Texture-only fabric hint
    if fabric_type:
        prompt_parts.append(f"{fabric_type} fabric texture")

    # Lighting hint (non-spatial)
    if lighting:
        prompt_parts.append(lighting)

    # SDXL-safe refiners (NO geometry / anatomy)
    if quality_boost:
        prompt_parts.extend([
            "high quality fabric texture",
            "photorealistic material",
            "natural light interaction",
            "soft realistic shadows",
            "fine surface detail",
            "sharp focus",
            "accurate colors"
        ])

    prompt = ", ".join(_dedupe(prompt_parts))
    return _clamp_length(prompt)


# ------------------------------------------------------------------
# Negative Prompt Builder
# ------------------------------------------------------------------

def build_negative_prompt(
    base_negative: str,
    strong: bool = True
) -> str:
    """
    Builds the negative diffusion prompt.

    IMPORTANT:
    - Strong negatives must come FIRST (SDXL behavior)
    - Prevents gray wash, black collapse, floating fabric
    """

    if not isinstance(base_negative, str):
        raise ValueError("Negative base prompt must be a string")

    strong_block = [
        # SDXL collapse killers (FIRST)
        "black image",
        "gray image",
        "low contrast",
        "washed out",
        "color banding",

        # Cloth failures
        "floating cloth",
        "detached fabric",
        "broken fabric continuity",
        "unrealistic folds",

        # Anatomy safety
        "broken anatomy",
        "extra limbs",
        "deformed body",
        "warped hands",
    ]

    quality_block = [
        "low resolution",
        "blurry",
        "flat lighting",
        "overexposed",
        "underexposed",
    ]

    neg_parts = []

    if strong:
        neg_parts.extend(strong_block)

    neg_parts.append(base_negative)
    neg_parts.extend(quality_block)

    prompt = ", ".join(_clean(neg_parts))
    return _clamp_length(prompt)
