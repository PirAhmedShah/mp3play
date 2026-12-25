"""Rich + TrueColor ANSI theme system and terminal text utilities for mp3play.

Provides:
- ``ColorCapability`` enum & ``detect_color_capability`` environment/TTY detector
- Frozen, slotted ``Theme`` dataclass and 7 curated built-in themes in ``THEMES``
- ``StyleEngine`` with pre-compiled / cached ANSI escape sequences across
  TRUECOLOR / ANSI256 / ANSI16 / NONE, cached Rich ``Theme`` conversion,
  fast RGB gradient interpolation, and cached ANSI-aware / CJK-accurate
  ``cell_width`` + ``truncate_cells`` helpers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from functools import lru_cache
import os
import re
import sys
from typing import TYPE_CHECKING, Any, Callable, TextIO

if TYPE_CHECKING:
    from rich.theme import Theme as RichTheme

__all__ = [
    "ANSI_RESET",
    "ColorCapability",
    "DEFAULT_THEME_NAME",
    "StyleEngine",
    "THEMES",
    "Theme",
    "cell_width",
    "detect_color_capability",
    "get_theme",
    "gradient_color",
    "hex_to_rgb",
    "list_themes",
    "rgb_to_ansi16",
    "rgb_to_hex",
    "rgb_to_xterm256",
    "strip_ansi",
    "truncate_cells",
]

ANSI_RESET: str = "\x1b[0m"
DEFAULT_THEME_NAME: str = "catppuccin"

# Matches CSI (\x1b[...m, including colon-separated SGR) and OSC (\x1b]...BEL/ST).
_ANSI_RE = re.compile(
    r"\x1b(?:\[[0-9:;<=>?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))"
)

# Strict 3- or 6-digit hexadecimal color body (kept for compatibility/reference).
_HEX_RE = re.compile(r"^[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?$")
_HEX_CHARS_ISSUPERSET: Callable[[str], bool] = frozenset("0123456789abcdefABCDEF").issuperset
_HEX_BYTE: tuple[str, ...] = tuple(f"{i:02x}" for i in range(256))

# Exact xterm-256 6x6x6 cube channel levels and decision midpoints.
_CUBE_LEVELS: tuple[int, ...] = (0, 95, 135, 175, 215, 255)
_CUBE_THRESHOLDS: tuple[int, ...] = (48, 115, 155, 195, 235)

# Standard ANSI 16-color SGR foreground codes paired with representative RGBs.
# Background SGR code is always (fg_code + 10).
_ANSI16_PALETTE: tuple[tuple[int, int, int, int], ...] = (
    (30, 0, 0, 0),        # black
    (31, 187, 0, 0),      # red
    (32, 0, 187, 0),      # green
    (33, 187, 187, 0),    # yellow
    (34, 0, 0, 187),      # blue
    (35, 187, 0, 187),    # magenta
    (36, 0, 187, 187),    # cyan
    (37, 187, 187, 187),  # white (light gray)
    (90, 85, 85, 85),     # bright black (dark gray)
    (91, 255, 85, 85),    # bright red
    (92, 85, 255, 85),    # bright green
    (93, 255, 255, 85),   # bright yellow
    (94, 85, 85, 255),    # bright blue
    (95, 255, 85, 255),   # bright magenta
    (96, 85, 255, 255),   # bright cyan
    (97, 255, 255, 255),  # bright white
)

# Lazily loaded rich.cells helpers (avoid importing rich on startup for ASCII paths).
_lazy_rich_cell_len: Callable[[str], int] | None = None
_lazy_rich_char_width: Callable[[str], int] | None = None


def _get_rich_cells() -> tuple[Callable[[str], int], Callable[[str], int]]:
    global _lazy_rich_cell_len, _lazy_rich_char_width
    if _lazy_rich_cell_len is None:
        from rich.cells import cell_len as _rc_len
        from rich.cells import get_character_cell_size as _rc_char_w

        _lazy_rich_cell_len = _rc_len
        _lazy_rich_char_width = _rc_char_w
    return _lazy_rich_cell_len, _lazy_rich_char_width  # type: ignore[return-value]


class ColorCapability(Enum):
    """Terminal color output fidelity levels, ordered lowest to highest."""

    NONE = 0
    ANSI16 = 1
    ANSI256 = 2
    TRUECOLOR = 3

    def __lt__(self, other: object) -> bool:
        if isinstance(other, ColorCapability):
            return self.value < other.value
        return NotImplemented

    def __le__(self, other: object) -> bool:
        if isinstance(other, ColorCapability):
            return self.value <= other.value
        return NotImplemented

    def __gt__(self, other: object) -> bool:
        if isinstance(other, ColorCapability):
            return self.value > other.value
        return NotImplemented

    def __ge__(self, other: object) -> bool:
        if isinstance(other, ColorCapability):
            return self.value >= other.value
        return NotImplemented


def detect_color_capability(
    stream: TextIO | Any | None = None,
    env: Mapping[str, str] | None = None,
) -> ColorCapability:
    """Detect terminal color capability for *stream* and environment *env*.

    Respects ``NO_COLOR``, ``TERM=dumb``, non-TTY streams,
    ``COLORTERM=truecolor|24bit``, and ``256color`` terminals.
    """
    environ = os.environ if env is None else env
    target = sys.stdout if stream is None else stream

    # https://no-color.org/ — any non-empty NO_COLOR disables ANSI colors.
    if environ.get("NO_COLOR"):
        return ColorCapability.NONE

    term = (environ.get("TERM") or "").strip().lower()
    if term == "dumb":
        return ColorCapability.NONE

    isatty = getattr(target, "isatty", None)
    if not callable(isatty):
        return ColorCapability.NONE
    try:
        if not isatty():
            return ColorCapability.NONE
    except (OSError, ValueError):
        return ColorCapability.NONE

    colorterm = (environ.get("COLORTERM") or "").strip().lower()
    if (
        "truecolor" in colorterm
        or "24bit" in colorterm
        or "truecolor" in term
        or "24bit" in term
        or "direct" in term
    ):
        return ColorCapability.TRUECOLOR

    if "256color" in term or "256" in colorterm:
        return ColorCapability.ANSI256

    return ColorCapability.ANSI16


# ---------------------------------------------------------------------------
# Color conversion helpers
# ---------------------------------------------------------------------------

def _is_valid_hex_body(body: str) -> bool:
    n = len(body)
    return (n == 6 or n == 3) and _HEX_CHARS_ISSUPERSET(body)


@lru_cache(maxsize=2048)
def hex_to_rgb(color: str) -> tuple[int, int, int]:
    """Parse a hex color string (``#rrggbb``, ``rrggbb``, or ``#rgb``) into RGB."""
    n = len(color)
    if n == 7 and color[0] == "#" and _HEX_CHARS_ISSUPERSET(color[1:]):
        val = int(color[1:], 16)
        return (val >> 16) & 0xFF, (val >> 8) & 0xFF, val & 0xFF
    s = color.strip()
    if s.startswith("#"):
        s = s[1:]
    if not _is_valid_hex_body(s):
        raise ValueError(f"invalid hex color: {color!r}")
    if len(s) == 3:
        s = s[0] * 2 + s[1] * 2 + s[2] * 2
    val = int(s, 16)
    return (val >> 16) & 0xFF, (val >> 8) & 0xFF, val & 0xFF


def rgb_to_hex(r: int, g: int, b: int) -> str:
    """Format clamped RGB integers (0..255) as a lowercase ``#rrggbb`` string."""
    cr = 0 if r < 0 else (255 if r > 255 else int(r))
    cg = 0 if g < 0 else (255 if g > 255 else int(g))
    cb = 0 if b < 0 else (255 if b > 255 else int(b))
    return f"#{_HEX_BYTE[cr]}{_HEX_BYTE[cg]}{_HEX_BYTE[cb]}"


def _cube_index(channel: int) -> int:
    if channel < _CUBE_THRESHOLDS[0]:
        return 0
    if channel < _CUBE_THRESHOLDS[1]:
        return 1
    if channel < _CUBE_THRESHOLDS[2]:
        return 2
    if channel < _CUBE_THRESHOLDS[3]:
        return 3
    if channel < _CUBE_THRESHOLDS[4]:
        return 4
    return 5


@lru_cache(maxsize=4096)
def rgb_to_xterm256(r: int, g: int, b: int) -> int:
    """Map an RGB triple to the nearest xterm-256 palette index (16..255)."""
    cr = 0 if r < 0 else (255 if r > 255 else int(r))
    cg = 0 if g < 0 else (255 if g > 255 else int(g))
    cb = 0 if b < 0 else (255 if b > 255 else int(b))

    # Nearest 6x6x6 color cube match.
    ri = _cube_index(cr)
    gi = _cube_index(cg)
    bi = _cube_index(cb)
    cube_idx = 16 + 36 * ri + 6 * gi + bi
    cube_r = _CUBE_LEVELS[ri]
    cube_g = _CUBE_LEVELS[gi]
    cube_b = _CUBE_LEVELS[bi]

    # Weighted perceptual squared distance (redmean-inspired 2:4:3).
    dr = cr - cube_r
    dg = cg - cube_g
    db = cb - cube_b
    cube_dist = 2 * dr * dr + 4 * dg * dg + 3 * db * db

    # Nearest 24-step grayscale ramp match (indices 232..255, values 8..238).
    gray_avg = (2 * cr + 4 * cg + 3 * cb) / 9.0
    if gray_avg < 4.0:
        gray_idx = 16
        gray_val = 0
    elif gray_avg > 246.5:
        gray_idx = 231
        gray_val = 255
    else:
        step = int((gray_avg - 8.0) / 10.0 + 0.5)
        step = 0 if step < 0 else (23 if step > 23 else step)
        gray_idx = 232 + step
        gray_val = 8 + 10 * step

    gr = cr - gray_val
    gg = cg - gray_val
    gb = cb - gray_val
    gray_dist = 2 * gr * gr + 4 * gg * gg + 3 * gb * gb

    return gray_idx if gray_dist < cube_dist else cube_idx


@lru_cache(maxsize=4096)
def rgb_to_ansi16(r: int, g: int, b: int) -> int:
    """Map an RGB triple to the nearest ANSI 16-color foreground SGR code.

    Returns an SGR code in ``30..37`` or ``90..97``. Add ``10`` for background.
    """
    cr = 0 if r < 0 else (255 if r > 255 else int(r))
    cg = 0 if g < 0 else (255 if g > 255 else int(g))
    cb = 0 if b < 0 else (255 if b > 255 else int(b))

    best_code = 37
    best_dist = 1 << 30
    for code, pr, pg, pb in _ANSI16_PALETTE:
        dr = cr - pr
        dg = cg - pg
        db = cb - pb
        dist = 2 * dr * dr + 4 * dg * dg + 3 * db * db
        if dist < best_dist:
            best_dist = dist
            best_code = code
    return best_code


# Bounded caches for gradient_color(t, c1, c2, c3)
_GRAD_ENDPOINTS_CACHE: dict[
    tuple[str, str, str | None],
    tuple[int, int, int, int, int, int, int, int, int, int, int, int],
] = {}
_GRAD_VAL_CACHE: dict[tuple[float, str, str, str | None], str] = {}


def gradient_color(
    t: float,
    c1: str,
    c2: str,
    c3: str | None = None,
) -> str:
    """Linearly interpolate between two or three hex colors at ``t`` in ``[0, 1]``."""
    if t <= 0.0 or t != t:
        r, g, b = hex_to_rgb(c1)
        return f"#{_HEX_BYTE[r]}{_HEX_BYTE[g]}{_HEX_BYTE[b]}"
    if t >= 1.0:
        r, g, b = hex_to_rgb(c3 if c3 is not None else c2)
        return f"#{_HEX_BYTE[r]}{_HEX_BYTE[g]}{_HEX_BYTE[b]}"

    vk = (t, c1, c2, c3)
    cached = _GRAD_VAL_CACHE.get(vk)
    if cached is not None:
        return cached

    ek = (c1, c2, c3)
    ep = _GRAD_ENDPOINTS_CACHE.get(ek)
    if ep is None:
        r1, g1, b1 = hex_to_rgb(c1)
        r2, g2, b2 = hex_to_rgb(c2)
        if c3 is None:
            r3, g3, b3 = r2, g2, b2
        else:
            r3, g3, b3 = hex_to_rgb(c3)
        ep = (
            r1, g1, b1,
            r2 - r1, g2 - g1, b2 - b1,
            r2, g2, b2,
            r3 - r2, g3 - g2, b3 - b2,
        )
        if len(_GRAD_ENDPOINTS_CACHE) >= 256:
            _GRAD_ENDPOINTS_CACHE.clear()
        _GRAD_ENDPOINTS_CACHE[ek] = ep

    r1, g1, b1, dr12, dg12, db12, r2, g2, b2, dr23, dg23, db23 = ep
    if c3 is None:
        r = int(r1 + dr12 * t + 0.5)
        g = int(g1 + dg12 * t + 0.5)
        b = int(b1 + db12 * t + 0.5)
    elif t <= 0.5:
        u = t * 2.0
        r = int(r1 + dr12 * u + 0.5)
        g = int(g1 + dg12 * u + 0.5)
        b = int(b1 + db12 * u + 0.5)
    else:
        u = (t - 0.5) * 2.0
        r = int(r2 + dr23 * u + 0.5)
        g = int(g2 + dg23 * u + 0.5)
        b = int(b2 + db23 * u + 0.5)

    res = f"#{_HEX_BYTE[r]}{_HEX_BYTE[g]}{_HEX_BYTE[b]}"
    if len(_GRAD_VAL_CACHE) >= 4096:
        _GRAD_VAL_CACHE.clear()
    _GRAD_VAL_CACHE[vk] = res
    return res


# ---------------------------------------------------------------------------
# Terminal cell-width & truncation utilities
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4096)
def _strip_ansi_cached(s: str) -> str:
    return _ANSI_RE.sub("", s)


def strip_ansi(s: str) -> str:
    """Remove ANSI CSI/OSC escape sequences from *s*."""
    if "\x1b" not in s:
        return s
    if len(s) <= 512:
        return _strip_ansi_cached(s)
    return _ANSI_RE.sub("", s)


@lru_cache(maxsize=4096)
def _cell_width_cached(s: str) -> int:
    if "\x1b" in s:
        s = _strip_ansi_cached(s)
        if not s:
            return 0
        if s.isascii() and s.isprintable():
            return len(s)
    cell_len, _ = _get_rich_cells()
    return cell_len(s)


def cell_width(s: str) -> int:
    """Compute terminal display width of *s* in cells.

    Uses a C-level printable-ASCII fast path, bounded LRU caching for short
    strings, strips ANSI escape sequences if present, and falls back to
    ``rich.cells.cell_len`` for CJK / emoji / combining characters.
    """
    if not s:
        return 0
    if s.isascii() and s.isprintable():
        return len(s)
    if len(s) <= 512:
        return _cell_width_cached(s)
    if "\x1b" in s:
        s = _ANSI_RE.sub("", s)
        if not s:
            return 0
        if s.isascii() and s.isprintable():
            return len(s)
    cell_len, _ = _get_rich_cells()
    return cell_len(s)


def _fit_plain_exact(s: str, limit: int) -> str:
    """Return the longest prefix of ANSI-free *s* whose cell width <= *limit*."""
    if limit <= 0 or not s:
        return ""
    if s.isascii() and s.isprintable():
        return s[:limit]
    _, char_width = _get_rich_cells()
    out: list[str] = []
    width = 0
    truncated = False
    for ch in s:
        cw = char_width(ch)
        if cw < 0:
            cw = 0
        if width + cw > limit:
            truncated = True
            break
        out.append(ch)
        width += cw
    # Avoid leaving a dangling zero-width joiner at a truncation boundary.
    if truncated:
        while out and out[-1] == "\u200d":
            out.pop()
    return "".join(out)


def _truncate_plain(s: str, max_width: int, ellipsis: str) -> str:
    """Truncate a plain (ANSI-free) string to at most *max_width* display cells."""
    if max_width <= 0 or not s:
        return ""

    # Printable ASCII fast path (no wide chars or combining marks).
    if s.isascii() and s.isprintable():
        if len(s) <= max_width:
            return s
        if not ellipsis:
            return s[:max_width]
        if ellipsis == "…":
            return "…" if max_width == 1 else s[: max_width - 1] + "…"
        ew = cell_width(ellipsis)
        if ew == 0:
            return s[:max_width]
        if max_width <= ew:
            return _fit_plain_exact(strip_ansi(ellipsis), max_width)
        return s[: max_width - ew] + ellipsis

    cell_len, _ = _get_rich_cells()
    if cell_len(s) <= max_width:
        return s

    if not ellipsis:
        return _fit_plain_exact(s, max_width)
    ew = 1 if ellipsis == "…" else cell_width(ellipsis)
    if ew == 0:
        return _fit_plain_exact(s, max_width)
    if max_width <= ew:
        return _fit_plain_exact(strip_ansi(ellipsis), max_width)

    return _fit_plain_exact(s, max_width - ew) + ellipsis


def _truncate_cells_uncached(s: str, max_width: int, ellipsis: str) -> str:
    if "\x1b" not in s:
        return _truncate_plain(s, max_width, ellipsis)

    if cell_width(s) <= max_width:
        return s

    ew = 0 if not ellipsis else (1 if ellipsis == "…" else cell_width(ellipsis))
    if max_width <= ew:
        return _fit_plain_exact(strip_ansi(ellipsis), max_width)

    _, char_width = _get_rich_cells()
    target = max_width - ew
    out: list[str] = []
    pending_ansi: list[str] = []
    width = 0
    pos = 0
    saw_ansi = False

    def _finish() -> str:
        while out and out[-1] == "\u200d":
            out.pop()
        if ellipsis:
            out.append(ellipsis)
        if saw_ansi:
            out.append(ANSI_RESET)
        return "".join(out)

    for match in _ANSI_RE.finditer(s):
        start, end = match.span()
        if start > pos:
            chunk = s[pos:start]
            if chunk.isascii() and chunk.isprintable():
                rem = target - width
                if len(chunk) <= rem:
                    if pending_ansi:
                        out.extend(pending_ansi)
                        pending_ansi.clear()
                        saw_ansi = True
                    out.append(chunk)
                    width += len(chunk)
                else:
                    if rem > 0:
                        if pending_ansi:
                            out.extend(pending_ansi)
                            pending_ansi.clear()
                            saw_ansi = True
                        out.append(chunk[:rem])
                    return _finish()
            else:
                for ch in chunk:
                    cw = char_width(ch)
                    if cw < 0:
                        cw = 0
                    if width + cw > target:
                        return _finish()
                    if pending_ansi:
                        out.extend(pending_ansi)
                        pending_ansi.clear()
                        saw_ansi = True
                    out.append(ch)
                    width += cw
        pending_ansi.append(match.group(0))
        pos = end

    if pos < len(s):
        chunk = s[pos:]
        if chunk.isascii() and chunk.isprintable():
            rem = target - width
            if len(chunk) <= rem:
                if pending_ansi:
                    out.extend(pending_ansi)
                    pending_ansi.clear()
                    saw_ansi = True
                out.append(chunk)
            elif rem > 0:
                if pending_ansi:
                    out.extend(pending_ansi)
                    pending_ansi.clear()
                    saw_ansi = True
                out.append(chunk[:rem])
        else:
            for ch in chunk:
                cw = char_width(ch)
                if cw < 0:
                    cw = 0
                if width + cw > target:
                    break
                if pending_ansi:
                    out.extend(pending_ansi)
                    pending_ansi.clear()
                    saw_ansi = True
                out.append(ch)
                width += cw

    return _finish()


@lru_cache(maxsize=4096)
def _truncate_cells_cached(s: str, max_width: int, ellipsis: str) -> str:
    return _truncate_cells_uncached(s, max_width, ellipsis)


def truncate_cells(s: str, max_width: int, ellipsis: str = "…") -> str:
    """Truncate *s* so its visible terminal width is at most *max_width* cells.

    Preserves wide Unicode characters cleanly without splitting combining marks,
    and keeps ANSI escape sequences balanced when *s* contains styled text.
    """
    if max_width <= 0 or not s:
        return ""

    if s.isascii() and s.isprintable():
        if len(s) <= max_width:
            return s
        if not ellipsis:
            return s[:max_width]
        if ellipsis == "…":
            return "…" if max_width == 1 else s[: max_width - 1] + "…"
        return _truncate_plain(s, max_width, ellipsis)

    if len(s) <= 512:
        return _truncate_cells_cached(s, max_width, ellipsis)
    return _truncate_cells_uncached(s, max_width, ellipsis)


# ---------------------------------------------------------------------------
# Theme definition & curated built-in themes
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Theme:
    """Immutable color palette for the mp3play TUI and Rich output."""

    name: str
    description: str

    # Core accents & semantic states
    primary: str
    secondary: str
    accent: str
    success: str
    warning: str
    error: str
    info: str

    # Typography & surfaces
    text: str
    text_dim: str
    muted: str
    surface: str
    border: str

    # Active selection highlight
    highlight_bg: str
    highlight_fg: str

    # Modal indicator badges
    mode_normal_bg: str
    mode_normal_fg: str
    mode_menu_bg: str
    mode_menu_fg: str
    mode_search_bg: str
    mode_search_fg: str
    mode_playlist_bg: str
    mode_playlist_fg: str

    # Progress bar & A-B loop
    bar_filled: str
    bar_empty: str
    bar_knob: str
    loop_marker: str

    # Spectrum visualizer & favorites
    viz_low: str
    viz_mid: str
    viz_high: str
    viz_peak: str
    favorite: str

    def color_map(self) -> dict[str, str]:
        """Return a mapping of all 31 palette field names to their hex values."""
        return dict(_get_compiled_theme(self).semantic_map)


_THEME_COLOR_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(Theme) if f.name not in ("name", "description")
)


THEMES: dict[str, Theme] = {
    "catppuccin": Theme(
        name="catppuccin",
        description="Catppuccin Mocha — warm pastel dark palette",
        primary="#89b4fa",       # Blue
        secondary="#cba6f7",     # Mauve
        accent="#f5c2e7",        # Pink
        success="#a6e3a1",       # Green
        warning="#f9e2af",       # Yellow
        error="#f38ba8",         # Red
        info="#89dceb",          # Sky
        text="#cdd6f4",          # Text
        text_dim="#a6adc8",      # Subtext0
        muted="#6c7086",         # Overlay0
        surface="#313244",       # Surface0
        border="#45475a",        # Surface1
        highlight_bg="#45475a",  # Surface1
        highlight_fg="#cdd6f4",  # Text
        mode_normal_bg="#89b4fa",
        mode_normal_fg="#11111b",
        mode_menu_bg="#f9e2af",
        mode_menu_fg="#11111b",
        mode_search_bg="#cba6f7",
        mode_search_fg="#11111b",
        mode_playlist_bg="#94e2d5",
        mode_playlist_fg="#11111b",
        bar_filled="#89b4fa",
        bar_empty="#45475a",
        bar_knob="#f5e0dc",
        loop_marker="#fab387",
        viz_low="#94e2d5",
        viz_mid="#89b4fa",
        viz_high="#f5c2e7",
        viz_peak="#f38ba8",
        favorite="#f9e2af",
    ),
    "dracula": Theme(
        name="dracula",
        description="Dracula — vivid gothic purple and neon accents",
        primary="#bd93f9",       # Purple
        secondary="#ff79c6",     # Pink
        accent="#8be9fd",        # Cyan
        success="#50fa7b",       # Green
        warning="#f1fa8c",       # Yellow
        error="#ff5555",         # Red
        info="#8be9fd",          # Cyan
        text="#f8f8f2",          # Foreground
        text_dim="#bfbfd0",      # Dim foreground
        muted="#6272a4",         # Comment
        surface="#282a36",       # Background
        border="#44475a",        # Current Line
        highlight_bg="#44475a",
        highlight_fg="#f8f8f2",
        mode_normal_bg="#bd93f9",
        mode_normal_fg="#282a36",
        mode_menu_bg="#ffb86c",
        mode_menu_fg="#282a36",
        mode_search_bg="#ff79c6",
        mode_search_fg="#282a36",
        mode_playlist_bg="#50fa7b",
        mode_playlist_fg="#282a36",
        bar_filled="#bd93f9",
        bar_empty="#44475a",
        bar_knob="#ff79c6",
        loop_marker="#ffb86c",
        viz_low="#50fa7b",
        viz_mid="#8be9fd",
        viz_high="#ff79c6",
        viz_peak="#f1fa8c",
        favorite="#f1fa8c",
    ),
    "nord": Theme(
        name="nord",
        description="Nord — crisp arctic frost blues and muted aurora tones",
        primary="#88c0d0",       # Frost cyan
        secondary="#81a1c1",     # Frost blue
        accent="#8fbcbb",        # Frost teal
        success="#a3be8c",       # Aurora green
        warning="#ebcb8b",       # Aurora yellow
        error="#bf616a",         # Aurora red
        info="#88c0d0",          # Frost cyan
        text="#eceff4",          # Snow Storm 3
        text_dim="#d8dee9",      # Snow Storm 1
        muted="#616e88",         # Polar Night muted
        surface="#2e3440",       # Polar Night 0
        border="#4c566a",        # Polar Night 3
        highlight_bg="#434c5e",  # Polar Night 2
        highlight_fg="#eceff4",
        mode_normal_bg="#88c0d0",
        mode_normal_fg="#2e3440",
        mode_menu_bg="#ebcb8b",
        mode_menu_fg="#2e3440",
        mode_search_bg="#b48ead",
        mode_search_fg="#2e3440",
        mode_playlist_bg="#a3be8c",
        mode_playlist_fg="#2e3440",
        bar_filled="#88c0d0",
        bar_empty="#434c5e",
        bar_knob="#eceff4",
        loop_marker="#d08770",
        viz_low="#8fbcbb",
        viz_mid="#81a1c1",
        viz_high="#b48ead",
        viz_peak="#ebcb8b",
        favorite="#ebcb8b",
    ),
    "gruvbox": Theme(
        name="gruvbox",
        description="Gruvbox Dark — warm retro groove with earthy amber and aqua",
        primary="#fabd2f",       # Yellow
        secondary="#fe8019",     # Orange
        accent="#8ec07c",        # Aqua
        success="#b8bb26",       # Green
        warning="#fabd2f",       # Yellow
        error="#fb4934",         # Red
        info="#83a598",          # Blue
        text="#ebdbb2",          # fg1
        text_dim="#bdae93",      # fg3
        muted="#928374",         # gray
        surface="#3c3836",       # bg1
        border="#504945",        # bg2
        highlight_bg="#504945",
        highlight_fg="#fbf1c7",
        mode_normal_bg="#83a598",
        mode_normal_fg="#282828",
        mode_menu_bg="#fabd2f",
        mode_menu_fg="#282828",
        mode_search_bg="#d3869b",
        mode_search_fg="#282828",
        mode_playlist_bg="#b8bb26",
        mode_playlist_fg="#282828",
        bar_filled="#b8bb26",
        bar_empty="#504945",
        bar_knob="#fabd2f",
        loop_marker="#fe8019",
        viz_low="#b8bb26",
        viz_mid="#fabd2f",
        viz_high="#fe8019",
        viz_peak="#fb4934",
        favorite="#fabd2f",
    ),
    "tokyo-night": Theme(
        name="tokyo-night",
        description="Tokyo Night — deep indigo midnight with neon city lights",
        primary="#7aa2f7",       # Blue
        secondary="#bb9af7",     # Purple
        accent="#7dcfff",        # Cyan
        success="#9ece6a",       # Green
        warning="#e0af68",       # Yellow
        error="#f7768e",         # Red/Coral
        info="#7dcfff",          # Cyan
        text="#c0caf5",          # Foreground
        text_dim="#a9b1d6",      # Foreground dark
        muted="#565f89",         # Comment
        surface="#24283b",       # Storm surface
        border="#414868",        # Terminal black
        highlight_bg="#292e42",
        highlight_fg="#c0caf5",
        mode_normal_bg="#7aa2f7",
        mode_normal_fg="#1a1b26",
        mode_menu_bg="#e0af68",
        mode_menu_fg="#1a1b26",
        mode_search_bg="#bb9af7",
        mode_search_fg="#1a1b26",
        mode_playlist_bg="#73daca",
        mode_playlist_fg="#1a1b26",
        bar_filled="#7aa2f7",
        bar_empty="#414868",
        bar_knob="#7dcfff",
        loop_marker="#ff9e64",
        viz_low="#73daca",
        viz_mid="#7aa2f7",
        viz_high="#bb9af7",
        viz_peak="#f7768e",
        favorite="#e0af68",
    ),
    "monokai": Theme(
        name="monokai",
        description="Monokai — classic high-contrast editor palette",
        primary="#66d9ef",       # Cyan
        secondary="#ae81ff",     # Purple
        accent="#f92672",        # Pink/Magenta
        success="#a6e22e",       # Green
        warning="#e6db74",       # Yellow
        error="#f92672",         # Red/Pink
        info="#66d9ef",          # Cyan
        text="#f8f8f2",          # Foreground
        text_dim="#cfcfc2",      # Dim text
        muted="#75715e",         # Comment
        surface="#3e3d32",       # Selection surface
        border="#49483e",        # Border
        highlight_bg="#49483e",
        highlight_fg="#f8f8f2",
        mode_normal_bg="#66d9ef",
        mode_normal_fg="#272822",
        mode_menu_bg="#e6db74",
        mode_menu_fg="#272822",
        mode_search_bg="#f92672",
        mode_search_fg="#f8f8f2",
        mode_playlist_bg="#a6e22e",
        mode_playlist_fg="#272822",
        bar_filled="#a6e22e",
        bar_empty="#49483e",
        bar_knob="#f8f8f2",
        loop_marker="#fd971f",
        viz_low="#a6e22e",
        viz_mid="#e6db74",
        viz_high="#fd971f",
        viz_peak="#f92672",
        favorite="#e6db74",
    ),
    "minimal": Theme(
        name="minimal",
        description="Minimal — crisp monochrome studio aesthetic with subtle accents",
        primary="#f5f5f5",
        secondary="#d4d4d4",
        accent="#38bdf8",
        success="#4ade80",
        warning="#facc15",
        error="#f87171",
        info="#a3a3a3",
        text="#e5e5e5",
        text_dim="#a3a3a3",
        muted="#737373",
        surface="#262626",
        border="#404040",
        highlight_bg="#404040",
        highlight_fg="#ffffff",
        mode_normal_bg="#e5e5e5",
        mode_normal_fg="#171717",
        mode_menu_bg="#a3a3a3",
        mode_menu_fg="#171717",
        mode_search_bg="#38bdf8",
        mode_search_fg="#171717",
        mode_playlist_bg="#d4d4d4",
        mode_playlist_fg="#171717",
        bar_filled="#e5e5e5",
        bar_empty="#404040",
        bar_knob="#ffffff",
        loop_marker="#facc15",
        viz_low="#737373",
        viz_mid="#d4d4d4",
        viz_high="#ffffff",
        viz_peak="#38bdf8",
        favorite="#facc15",
    ),
}


@dataclass(slots=True)
class _CompiledTheme:
    """Pre-decoded lookup tables and cached RichTheme for an immutable ``Theme``."""

    semantic_map: dict[str, str]
    color_lookup: dict[str, str]
    rgb_lookup: dict[str, tuple[int, int, int]]
    viz_endpoints: tuple[int, int, int, int, int, int, int, int, int, int, int, int, str, str]
    viz_hex_cache: dict[float, str]
    rich_theme: Any  # RichTheme | None


_COMPILED_THEME_CACHE: dict[Theme, _CompiledTheme] = {}


def _get_compiled_theme(theme: Theme) -> _CompiledTheme:
    compiled = _COMPILED_THEME_CACHE.get(theme)
    if compiled is not None:
        return compiled

    semantic_map: dict[str, str] = {}
    color_lookup: dict[str, str] = {}
    rgb_lookup: dict[str, tuple[int, int, int]] = {}
    for fname in _THEME_COLOR_FIELDS:
        hx = getattr(theme, fname)
        semantic_map[fname] = hx
        color_lookup[fname] = hx
        color_lookup[hx] = hx
        try:
            rgb = hex_to_rgb(hx)
        except ValueError:
            continue
        rgb_lookup[fname] = rgb
        rgb_lookup[hx] = rgb

    r1, g1, b1 = hex_to_rgb(theme.viz_low)
    r2, g2, b2 = hex_to_rgb(theme.viz_mid)
    r3, g3, b3 = hex_to_rgb(theme.viz_high)
    hex1 = f"#{_HEX_BYTE[r1]}{_HEX_BYTE[g1]}{_HEX_BYTE[b1]}"
    hex3 = f"#{_HEX_BYTE[r3]}{_HEX_BYTE[g3]}{_HEX_BYTE[b3]}"
    viz_endpoints = (
        r1, g1, b1,
        r2 - r1, g2 - g1, b2 - b1,
        r2, g2, b2,
        r3 - r2, g3 - g2, b3 - b2,
        hex1, hex3,
    )
    compiled = _CompiledTheme(
        semantic_map=semantic_map,
        color_lookup=color_lookup,
        rgb_lookup=rgb_lookup,
        viz_endpoints=viz_endpoints,
        viz_hex_cache={},
        rich_theme=None,
    )
    if len(_COMPILED_THEME_CACHE) >= 32:
        _COMPILED_THEME_CACHE.clear()
    _COMPILED_THEME_CACHE[theme] = compiled
    return compiled


def get_theme(name: str, *, fallback: bool = True) -> Theme:
    """Look up a built-in theme by *name* (case-insensitive, ``_`` -> ``-``).

    When *fallback* is ``True`` (default), unknown or empty names return the
    default ``catppuccin`` theme instead of raising ``KeyError``.
    """
    if name:
        theme = THEMES.get(name)
        if theme is not None:
            return theme
        key = name.strip().lower().replace("_", "-").replace(" ", "-")
        theme = THEMES.get(key)
        if theme is not None:
            return theme
    if fallback:
        return THEMES[DEFAULT_THEME_NAME]
    raise KeyError(f"unknown theme: {name!r} (available: {', '.join(THEMES)})")


def list_themes() -> list[str]:
    """Return the ordered list of built-in theme names."""
    return list(THEMES.keys())


# ---------------------------------------------------------------------------
# Descriptor supporting both StyleEngine.gradient_color(...) and
# engine.gradient_color(...) (with semantic theme field resolution on instances)
# ---------------------------------------------------------------------------

class _GradientDescriptor:
    def __get__(self, obj: StyleEngine | None, owner: type[StyleEngine] | None = None):
        if obj is None:
            return gradient_color
        return obj._bound_gradient


# ---------------------------------------------------------------------------
# StyleEngine
# ---------------------------------------------------------------------------

class StyleEngine:
    """Fast ANSI + Rich styling engine backed by a ``Theme`` and ``ColorCapability``.

    Pre-compiles and caches resolved ANSI escape codes per color and per
    attribute tuple across theme switches so high-FPS terminal rendering does
    minimal allocation.
    """

    def __init__(
        self,
        theme: Theme | str = DEFAULT_THEME_NAME,
        capability: ColorCapability | None = None,
    ) -> None:
        self._theme: Theme = theme if isinstance(theme, Theme) else get_theme(theme)
        self._capability: ColorCapability = (
            detect_color_capability() if capability is None else capability
        )
        self._compiled: _CompiledTheme = _get_compiled_theme(self._theme)
        self._color_lookup: dict[str, str] = self._compiled.color_lookup
        self._rgb_lookup: dict[str, tuple[int, int, int]] = self._compiled.rgb_lookup
        self._viz_hex_cache: dict[float, str] = self._compiled.viz_hex_cache

        self._cap_theme_caches: dict[
            tuple[Theme, ColorCapability],
            tuple[
                dict[str, str],
                dict[str, str],
                dict[tuple[str | None, str | None, bool, bool, bool, bool], str],
            ],
        ] = {}
        self._fg_cache: dict[str, str] = {}
        self._bg_cache: dict[str, str] = {}
        self._sgr_cache: dict[tuple[str | None, str | None, bool, bool, bool, bool], str] = {}
        self._rich_theme_cache: RichTheme | None = self._compiled.rich_theme
        self._bound_gradient = self._gradient_color
        self._bind_active_caches()

    def _bind_active_caches(self) -> None:
        ck = (self._theme, self._capability)
        entry = self._cap_theme_caches.get(ck)
        if entry is None:
            fg_cache: dict[str, str] = {}
            bg_cache: dict[str, str] = {}
            sgr_cache: dict[tuple[str | None, str | None, bool, bool, bool, bool], str] = {}
            if self._capability != ColorCapability.NONE:
                rgb_sgr = self._rgb_sgr_param
                for token, (r, g, b) in self._rgb_lookup.items():
                    param = rgb_sgr(r, g, b, is_bg=False)
                    if param:
                        fg_cache[token] = f"\x1b[{param}m"
            entry = (fg_cache, bg_cache, sgr_cache)
            if len(self._cap_theme_caches) >= 32:
                self._cap_theme_caches.clear()
            self._cap_theme_caches[ck] = entry
        self._fg_cache, self._bg_cache, self._sgr_cache = entry
        self._rich_theme_cache = self._compiled.rich_theme

    @property
    def theme(self) -> Theme:
        return self._theme

    @property
    def capability(self) -> ColorCapability:
        return self._capability

    def set_theme(self, theme: Theme | str) -> None:
        """Switch the active theme and activate its cached escape sequences."""
        new_theme = theme if isinstance(theme, Theme) else get_theme(theme)
        if new_theme is self._theme:
            return
        self._theme = new_theme
        self._compiled = _get_compiled_theme(new_theme)
        self._color_lookup = self._compiled.color_lookup
        self._rgb_lookup = self._compiled.rgb_lookup
        self._viz_hex_cache = self._compiled.viz_hex_cache
        self._bind_active_caches()

    def set_capability(self, capability: ColorCapability) -> None:
        """Switch color capability level and activate its cached escape sequences."""
        if capability != self._capability:
            self._capability = capability
            self._bind_active_caches()

    def _clear_caches(self) -> None:
        self._fg_cache.clear()
        self._bg_cache.clear()
        self._sgr_cache.clear()
        self._cap_theme_caches.clear()
        self._rich_theme_cache = None

    def resolve_color(self, color: str | None) -> str | None:
        """Resolve a hex string or semantic ``Theme`` field name into a hex string."""
        if not color:
            return None
        hit = self._color_lookup.get(color)
        if hit is not None:
            return hit
        n = len(color)
        if n == 7 and color[0] == "#" and _HEX_CHARS_ISSUPERSET(color[1:]):
            return color
        stripped = color.strip()
        if not stripped:
            return None
        hit = self._color_lookup.get(stripped)
        if hit is not None:
            return hit
        if stripped[0] == "#":
            body = stripped[1:]
            return stripped if _is_valid_hex_body(body) else None
        if _is_valid_hex_body(stripped):
            return f"#{stripped}"
        return None

    def _gradient_color(
        self,
        t: float,
        c1: str,
        c2: str,
        c3: str | None = None,
    ) -> str:
        lookup = self._color_lookup
        h1 = lookup.get(c1) or self.resolve_color(c1) or c1
        h2 = lookup.get(c2) or self.resolve_color(c2) or c2
        h3 = (lookup.get(c3) or self.resolve_color(c3) or c3) if c3 is not None else None
        return gradient_color(t, h1, h2, h3)

    def _color_sgr_param(self, color: str, *, is_bg: bool) -> str:
        """Return just the SGR parameter fragment (without ``\\x1b[`` / ``m``)."""
        if self._capability == ColorCapability.NONE:
            return ""
        rgb = self._rgb_lookup.get(color)
        if rgb is None:
            resolved = self.resolve_color(color)
            if not resolved:
                return ""
            try:
                rgb = hex_to_rgb(resolved)
            except ValueError:
                return ""
        return self._rgb_sgr_param(rgb[0], rgb[1], rgb[2], is_bg=is_bg)

    def _rgb_sgr_param(self, r: int, g: int, b: int, *, is_bg: bool) -> str:
        cap = self._capability
        if cap == ColorCapability.NONE:
            return ""
        cr = 0 if r < 0 else (255 if r > 255 else int(r))
        cg = 0 if g < 0 else (255 if g > 255 else int(g))
        cb = 0 if b < 0 else (255 if b > 255 else int(b))
        if cap == ColorCapability.TRUECOLOR:
            return f"{'48' if is_bg else '38'};2;{cr};{cg};{cb}"
        if cap == ColorCapability.ANSI256:
            return f"{'48' if is_bg else '38'};5;{rgb_to_xterm256(cr, cg, cb)}"
        if cap == ColorCapability.ANSI16:
            code = rgb_to_ansi16(cr, cg, cb)
            return str(code + 10 if is_bg else code)
        return ""

    def fg_seq(self, color: str | None) -> str:
        """Return the cached ANSI foreground escape sequence for *color*."""
        if not color or self._capability == ColorCapability.NONE:
            return ""
        cached = self._fg_cache.get(color)
        if cached is not None:
            return cached
        param = self._color_sgr_param(color, is_bg=False)
        seq = f"\x1b[{param}m" if param else ""
        if len(self._fg_cache) < 2048:
            self._fg_cache[color] = seq
        return seq

    def bg_seq(self, color: str | None) -> str:
        """Return the cached ANSI background escape sequence for *color*."""
        if not color or self._capability == ColorCapability.NONE:
            return ""
        cached = self._bg_cache.get(color)
        if cached is not None:
            return cached
        param = self._color_sgr_param(color, is_bg=True)
        seq = f"\x1b[{param}m" if param else ""
        if len(self._bg_cache) < 2048:
            self._bg_cache[color] = seq
        return seq

    def fg_rgb_seq(self, r: int, g: int, b: int) -> str:
        """Return an ANSI foreground escape sequence for an RGB triple."""
        param = self._rgb_sgr_param(r, g, b, is_bg=False)
        return f"\x1b[{param}m" if param else ""

    def bg_rgb_seq(self, r: int, g: int, b: int) -> str:
        """Return an ANSI background escape sequence for an RGB triple."""
        param = self._rgb_sgr_param(r, g, b, is_bg=True)
        return f"\x1b[{param}m" if param else ""

    def paint(
        self,
        text: str,
        fg: str | None = None,
        bg: str | None = None,
        bold: bool = False,
        dim: bool = False,
        italic: bool = False,
        underline: bool = False,
    ) -> str:
        """Wrap *text* in compact, cached ANSI escape codes matching capability.

        Accepts either hex colors (``"#89b4fa"``) or semantic ``Theme`` field
        names (``"primary"``, ``"viz_high"``) for *fg* and *bg*. Returns *text*
        unchanged when ``capability == ColorCapability.NONE`` or *text* is empty.
        """
        if not text or self._capability == ColorCapability.NONE:
            return text

        # Fast path for the most frequent case: foreground color only (no 6-tuple alloc).
        if bg is None and not (bold or dim or italic or underline):
            if not fg:
                return text
            prefix = self._fg_cache.get(fg)
            if prefix is None:
                prefix = self.fg_seq(fg)
            return f"{prefix}{text}{ANSI_RESET}" if prefix else text

        key = (fg, bg, bold, dim, italic, underline)
        prefix = self._sgr_cache.get(key)
        if prefix is None:
            params: list[str] = []
            if bold:
                params.append("1")
            if dim:
                params.append("2")
            if italic:
                params.append("3")
            if underline:
                params.append("4")
            if fg:
                p = self._color_sgr_param(fg, is_bg=False)
                if p:
                    params.append(p)
            if bg:
                p = self._color_sgr_param(bg, is_bg=True)
                if p:
                    params.append(p)
            prefix = f"\x1b[{';'.join(params)}m" if params else ""
            if len(self._sgr_cache) < 4096:
                self._sgr_cache[key] = prefix

        if not prefix:
            return text
        return f"{prefix}{text}{ANSI_RESET}"

    def viz_color(self, level: float) -> str:
        """Return the theme's interpolated spectrum hex color for *level* in ``[0, 1]``."""
        cache = self._viz_hex_cache
        hit = cache.get(level)
        if hit is not None:
            return hit

        r1, g1, b1, dr12, dg12, db12, r2, g2, b2, dr23, dg23, db23, hex1, hex3 = (
            self._compiled.viz_endpoints
        )
        if level <= 0.0 or level != level:
            return hex1
        if level >= 1.0:
            return hex3
        if level <= 0.5:
            u = level * 2.0
            r = int(r1 + dr12 * u + 0.5)
            g = int(g1 + dg12 * u + 0.5)
            b = int(b1 + db12 * u + 0.5)
        else:
            u = (level - 0.5) * 2.0
            r = int(r2 + dr23 * u + 0.5)
            g = int(g2 + dg23 * u + 0.5)
            b = int(b2 + db23 * u + 0.5)

        res = f"#{_HEX_BYTE[r]}{_HEX_BYTE[g]}{_HEX_BYTE[b]}"
        if len(cache) >= 2048:
            cache.clear()
        cache[level] = res
        return res

    def rich_color_system(self) -> str | None:
        """Return the matching Rich ``Console(color_system=...)`` string."""
        cap = self._capability
        if cap == ColorCapability.TRUECOLOR:
            return "truecolor"
        if cap == ColorCapability.ANSI256:
            return "256"
        if cap == ColorCapability.ANSI16:
            return "standard"
        return None

    def to_rich_theme(self) -> RichTheme:
        """Convert the active ``Theme`` into a ``rich.theme.Theme`` for Rich components."""
        if self._rich_theme_cache is not None:
            return self._rich_theme_cache
        if self._compiled.rich_theme is not None:
            self._rich_theme_cache = self._compiled.rich_theme
            return self._rich_theme_cache

        from rich.theme import Theme as RichTheme

        t = self._theme
        styles: dict[str, str] = {
            # Direct palette tokens
            "primary": t.primary,
            "secondary": t.secondary,
            "accent": t.accent,
            "success": t.success,
            "warning": t.warning,
            "error": t.error,
            "info": t.info,
            "text": t.text,
            "text_dim": t.text_dim,
            "muted": t.muted,
            "surface": f"on {t.surface}",
            "border": t.border,
            "highlight_bg": f"on {t.highlight_bg}",
            "highlight_fg": t.highlight_fg,
            "bar_filled": t.bar_filled,
            "bar_empty": t.bar_empty,
            "bar_knob": t.bar_knob,
            "loop_marker": t.loop_marker,
            "viz_low": t.viz_low,
            "viz_mid": t.viz_mid,
            "viz_high": t.viz_high,
            "viz_peak": t.viz_peak,
            "favorite": t.favorite,
            # Composite UI styles for Rich tables/panels
            "title": f"bold {t.primary}",
            "subtitle": t.secondary,
            "dim": t.text_dim,
            "key": f"bold {t.accent}",
            "highlight": f"bold {t.highlight_fg} on {t.highlight_bg}",
            "mode.normal": f"bold {t.mode_normal_fg} on {t.mode_normal_bg}",
            "mode.menu": f"bold {t.mode_menu_fg} on {t.mode_menu_bg}",
            "mode.search": f"bold {t.mode_search_fg} on {t.mode_search_bg}",
            "mode.playlist": f"bold {t.mode_playlist_fg} on {t.mode_playlist_bg}",
        }
        rt = RichTheme(styles)
        self._compiled.rich_theme = rt
        self._rich_theme_cache = rt
        return rt

    gradient_color = _GradientDescriptor()
    cell_width = staticmethod(cell_width)
    truncate_cells = staticmethod(truncate_cells)
    strip_ansi = staticmethod(strip_ansi)
