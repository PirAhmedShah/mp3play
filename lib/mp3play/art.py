"""Pillow-powered terminal album cover art renderer for mp3play.

Renders embedded album cover images into crisp Unicode half-block TrueColor /
xterm-256 ANSI art or ASCII luminance fallback art, with a styled vinyl
placeholder card when cover art is absent or corrupt.

Uses ``functools.lru_cache`` keyed by ``(blake2b_digest, width, height,
capability)`` so 15–30 FPS UI redraws perform zero repeated image decoding.
"""

from __future__ import annotations

import functools
import hashlib
import io
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .themes import (
    ANSI_RESET,
    ColorCapability,
    DEFAULT_THEME_NAME,
    StyleEngine,
    Theme,
    detect_color_capability,
    get_theme,
    rgb_to_ansi16,
    rgb_to_xterm256,
)

__all__ = [
    "ASCII_LUMINANCE_RAMP",
    "AlbumArtRenderer",
    "UPPER_HALF_BLOCK",
]

UPPER_HALF_BLOCK: str = "▀"
ASCII_LUMINANCE_RAMP: str = " .:-=+*#%@"

# Dark neutral backing when compositing images with alpha transparency.
_ALPHA_BG_RGB: tuple[int, int, int] = (24, 24, 32)

# Thread-local transport slot so the LRU cache key stores only the 16-byte
# blake2b digest rather than retaining megabytes of raw JPEG/PNG buffers.
_tls = threading.local()


def _decode_and_resize(raw_bytes: bytes, width: int, height: int) -> np.ndarray | None:
    """Decode *raw_bytes* with Pillow and center-crop/resize to ``(height*2, width, 3)``."""
    target_size = (width, height * 2)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            try:
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass

            # Scale 16-bit grayscale images down to 8-bit instead of letting
            # Pillow's convert("RGB") clamp all values > 255 to solid white.
            if img.mode.startswith("I;16"):
                arr16 = np.asarray(img, dtype=np.uint16)
                trns = img.info.get("transparency")
                scaled8 = (arr16 >> 8).astype(np.uint8)
                if isinstance(trns, int):
                    alpha = np.where(arr16 == trns, np.uint8(0), np.uint8(255))
                    rgba = Image.fromarray(
                        np.stack((scaled8, scaled8, scaled8, alpha), axis=-1)
                    )
                    bg = Image.new("RGBA", rgba.size, (*_ALPHA_BG_RGB, 255))
                    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb = Image.fromarray(scaled8).convert("RGB")
            # Composite transparent images (RGBA/LA/PA/RGBa or PNG tRNS chunk)
            # cleanly onto a dark neutral backing.
            elif (
                img.mode in ("RGBA", "LA", "PA", "RGBa")
                or "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (*_ALPHA_BG_RGB, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            elif img.mode != "RGB":
                rgb = img.convert("RGB")
            else:
                rgb = img

            fitted = ImageOps.fit(
                rgb,
                target_size,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
            pixels = np.asarray(fitted, dtype=np.uint8)
            if pixels.shape != (height * 2, width, 3):
                return None
            return pixels
    except Exception:
        return None


def _render_pixels_truecolor(pixels: np.ndarray) -> tuple[str, ...]:
    """Render ``(H*2, W, 3)`` uint8 RGB array as 24-bit half-block ANSI lines."""
    rows_px, width, _ = pixels.shape
    lines: list[str] = []

    for y in range(0, rows_px, 2):
        top_row = pixels[y]
        bot_row = pixels[y + 1]
        parts: list[str] = []
        prev_top: tuple[int, int, int] | None = None
        prev_bot: tuple[int, int, int] | None = None

        for x in range(width):
            tr = int(top_row[x, 0])
            tg = int(top_row[x, 1])
            tb = int(top_row[x, 2])
            br = int(bot_row[x, 0])
            bg = int(bot_row[x, 1])
            bb = int(bot_row[x, 2])
            cur_top = (tr, tg, tb)
            cur_bot = (br, bg, bb)

            if cur_top != prev_top and cur_bot != prev_bot:
                parts.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m")
                prev_top = cur_top
                prev_bot = cur_bot
            elif cur_top != prev_top:
                parts.append(f"\x1b[38;2;{tr};{tg};{tb}m")
                prev_top = cur_top
            elif cur_bot != prev_bot:
                parts.append(f"\x1b[48;2;{br};{bg};{bb}m")
                prev_bot = cur_bot

            parts.append(UPPER_HALF_BLOCK)

        parts.append(ANSI_RESET)
        lines.append("".join(parts))

    return tuple(lines)


def _render_pixels_ansi256(pixels: np.ndarray) -> tuple[str, ...]:
    """Render ``(H*2, W, 3)`` uint8 RGB array as xterm-256 half-block ANSI lines."""
    rows_px, width, _ = pixels.shape
    lines: list[str] = []

    for y in range(0, rows_px, 2):
        top_row = pixels[y]
        bot_row = pixels[y + 1]
        parts: list[str] = []
        prev_fg: int = -1
        prev_bg: int = -1

        for x in range(width):
            fg = rgb_to_xterm256(
                int(top_row[x, 0]), int(top_row[x, 1]), int(top_row[x, 2])
            )
            bg = rgb_to_xterm256(
                int(bot_row[x, 0]), int(bot_row[x, 1]), int(bot_row[x, 2])
            )

            if fg != prev_fg and bg != prev_bg:
                parts.append(f"\x1b[38;5;{fg};48;5;{bg}m")
                prev_fg = fg
                prev_bg = bg
            elif fg != prev_fg:
                parts.append(f"\x1b[38;5;{fg}m")
                prev_fg = fg
            elif bg != prev_bg:
                parts.append(f"\x1b[48;5;{bg}m")
                prev_bg = bg

            parts.append(UPPER_HALF_BLOCK)

        parts.append(ANSI_RESET)
        lines.append("".join(parts))

    return tuple(lines)


def _render_pixels_ascii(
    pixels: np.ndarray,
    *,
    colored_ansi16: bool,
) -> tuple[str, ...]:
    """Render ``(H*2, W, 3)`` uint8 RGB array as ASCII luminance art."""
    # Average vertical pixel pairs -> (H, W, 3) float32
    pair_rgb = 0.5 * (
        pixels[0::2].astype(np.float32) + pixels[1::2].astype(np.float32)
    )
    # Rec. 601 perceived luminance in [0, 255]
    lum = (
        0.299 * pair_rgb[:, :, 0]
        + 0.587 * pair_rgb[:, :, 1]
        + 0.114 * pair_rgb[:, :, 2]
    )
    ramp_len = len(ASCII_LUMINANCE_RAMP)
    indices = np.clip((lum * (ramp_len / 256.0)).astype(np.int32), 0, ramp_len - 1)

    height, width = indices.shape
    lines: list[str] = []

    if not colored_ansi16:
        for r in range(height):
            row_idx = indices[r]
            lines.append("".join(ASCII_LUMINANCE_RAMP[int(i)] for i in row_idx))
        return tuple(lines)

    for r in range(height):
        row_idx = indices[r]
        row_rgb = pair_rgb[r]
        parts: list[str] = []
        prev_code: int = -1

        for x in range(width):
            ch = ASCII_LUMINANCE_RAMP[int(row_idx[x])]
            code = rgb_to_ansi16(
                int(row_rgb[x, 0] + 0.5),
                int(row_rgb[x, 1] + 0.5),
                int(row_rgb[x, 2] + 0.5),
            )
            if code != prev_code:
                parts.append(f"\x1b[{code}m")
                prev_code = code
            parts.append(ch)

        parts.append(ANSI_RESET)
        lines.append("".join(parts))

    return tuple(lines)


@functools.lru_cache(maxsize=64)
def _render_cover_cached(
    digest: bytes,
    width: int,
    height: int,
    capability: ColorCapability,
) -> tuple[str, ...] | None:
    """LRU-cached image decode + ANSI render keyed by ``(digest, width, height, cap)``.

    Returns ``None`` if the image bytes are corrupt/unreadable so callers can
    fall back to the currently active theme's placeholder without re-decoding.
    """
    _ = digest  # Explicitly part of the lru_cache key.
    raw_bytes: bytes | None = getattr(_tls, "pending_bytes", None)
    if not raw_bytes:
        return None

    pixels = _decode_and_resize(raw_bytes, width, height)
    if pixels is None:
        return None

    if capability == ColorCapability.TRUECOLOR:
        return _render_pixels_truecolor(pixels)
    if capability == ColorCapability.ANSI256:
        return _render_pixels_ansi256(pixels)
    if capability == ColorCapability.ANSI16:
        return _render_pixels_ascii(pixels, colored_ansi16=True)
    return _render_pixels_ascii(pixels, colored_ansi16=False)


@functools.lru_cache(maxsize=64)
def _render_placeholder_cached(
    width: int,
    height: int,
    theme: Theme,
    capability: ColorCapability,
) -> tuple[str, ...]:
    """Build a styled vinyl / music-note placeholder card of exact ``(width, height)``."""
    engine = StyleEngine(theme, capability)
    bg = theme.surface
    colored = capability != ColorCapability.NONE

    # Very compact cards: padded tile with centered music note.
    if width < 6 or height < 4:
        cy = height // 2
        cx = width // 2
        lines: list[str] = []
        for y in range(height):
            if y == cy:
                left = " " * cx
                right = " " * (width - cx - 1)
                row = (
                    (engine.paint(left, fg=theme.text_dim, bg=bg) if left else "")
                    + engine.paint("♪", fg=theme.accent, bg=bg, bold=True)
                    + (engine.paint(right, fg=theme.text_dim, bg=bg) if right else "")
                )
            else:
                row = engine.paint(" " * width, fg=theme.text_dim, bg=bg)
            if colored and not row.endswith(ANSI_RESET):
                row += ANSI_RESET
            lines.append(row)
        return tuple(lines)

    inner_w = width - 2
    inner_h = height - 2
    cx = (inner_w - 1) * 0.5
    cy = (inner_h - 1) * 0.5
    # Terminal cells are roughly 1:2 (width:height), so scale axes to form a visual circle.
    rx = max(1.0, min(inner_w * 0.44, inner_h * 0.92))
    ry = max(1.0, min(inner_h * 0.44, inner_w * 0.24))

    two_note = inner_w >= 10 and inner_w % 2 == 0
    center_x = (inner_w // 2 - 1) if two_note else (inner_w // 2)
    center_y = (inner_h - 1) // 2

    lines = []
    top_border = engine.paint("╭" + "─" * inner_w + "╮", fg=theme.border, bg=bg)
    if colored and not top_border.endswith(ANSI_RESET):
        top_border += ANSI_RESET
    lines.append(top_border)

    for y in range(inner_h):
        ny = (y - cy) / ry
        runs: list[tuple[str, str, bool, list[str]]] = [
            (theme.border, bg, False, ["│"])
        ]

        for x in range(inner_w):
            # Centered music note emblem inside the vinyl spindle label.
            if y == center_y and two_note and x == center_x:
                ch, fg_c, bg_c, is_bold = "♪", theme.accent, theme.highlight_bg, True
            elif y == center_y and two_note and x == center_x + 1:
                ch, fg_c, bg_c, is_bold = "♫", theme.primary, theme.highlight_bg, True
            elif y == center_y and not two_note and x == center_x:
                ch, fg_c, bg_c, is_bold = "♫", theme.accent, theme.highlight_bg, True
            else:
                nx = (x - cx) / rx
                dist = math.hypot(nx, ny)
                is_bold = False
                if dist <= 0.40:
                    # Vinyl center label disc.
                    ch, fg_c, bg_c = " ", theme.primary, theme.highlight_bg
                elif dist <= 0.50:
                    # Crisp ring around the center label.
                    ch, fg_c, bg_c = "·", theme.primary, bg
                elif dist <= 0.96:
                    # Grooved vinyl surface with subtle diagonal light sheen.
                    diag = nx + ny
                    if -0.95 <= diag <= -0.25 and dist <= 0.86:
                        ch, fg_c, bg_c = "▒", theme.secondary, bg
                    elif dist >= 0.84:
                        ch, fg_c, bg_c = "░", theme.muted, bg
                    else:
                        ch, fg_c, bg_c = "░", theme.text_dim, bg
                else:
                    ch, fg_c, bg_c = " ", theme.text_dim, bg

            prev_fg, prev_bg, prev_bold, prev_chars = runs[-1]
            if fg_c == prev_fg and bg_c == prev_bg and is_bold == prev_bold:
                prev_chars.append(ch)
            else:
                runs.append((fg_c, bg_c, is_bold, [ch]))

        prev_fg, prev_bg, prev_bold, prev_chars = runs[-1]
        if theme.border == prev_fg and bg == prev_bg and not prev_bold:
            prev_chars.append("│")
        else:
            runs.append((theme.border, bg, False, ["│"]))

        row = "".join(
            engine.paint("".join(chars), fg=fg_c, bg=bg_c, bold=is_bold)
            for fg_c, bg_c, is_bold, chars in runs
        )
        if colored and not row.endswith(ANSI_RESET):
            row += ANSI_RESET
        lines.append(row)

    bot_border = engine.paint("╰" + "─" * inner_w + "╯", fg=theme.border, bg=bg)
    if colored and not bot_border.endswith(ANSI_RESET):
        bot_border += ANSI_RESET
    lines.append(bot_border)
    return tuple(lines)


class AlbumArtRenderer:
    """High-FPS Pillow album cover renderer with LRU caching and styled placeholder."""

    def __init__(
        self,
        theme: Theme | str = DEFAULT_THEME_NAME,
        capability: ColorCapability | None = None,
    ) -> None:
        self._theme: Theme = theme if isinstance(theme, Theme) else get_theme(theme)
        self._capability: ColorCapability | None = capability
        # Fast-path single-entry identity cache for immutable bytes objects so
        # redrawing the same active cover at 30 FPS skips re-hashing. Stored as
        # a single immutable tuple so concurrent reads/writes are atomic.
        self._last_entry: tuple[bytes, bytes] | None = None

    @property
    def theme(self) -> Theme:
        return self._theme

    @property
    def capability(self) -> ColorCapability | None:
        return self._capability

    def set_theme(self, theme: Theme | str) -> None:
        """Update the default theme used for placeholder cards."""
        self._theme = theme if isinstance(theme, Theme) else get_theme(theme)

    def set_capability(self, capability: ColorCapability | None) -> None:
        """Update the default color capability (``None`` auto-detects)."""
        self._capability = capability

    def _resolve_capability(
        self, capability: ColorCapability | None
    ) -> ColorCapability:
        if capability is not None:
            return capability
        if self._capability is not None:
            return self._capability
        return detect_color_capability()

    def _resolve_theme(self, theme: Theme | str | None) -> Theme:
        if theme is None:
            return self._theme
        return theme if isinstance(theme, Theme) else get_theme(theme)

    def _digest_bytes(self, data: bytes | bytearray | memoryview) -> tuple[bytes, bytes]:
        """Return ``(raw_bytes, blake2b_16_digest)`` with fast path for active cover."""
        if isinstance(data, bytes):
            last = self._last_entry
            if last is not None and last[0] is data:
                return last
            digest = hashlib.blake2b(data, digest_size=16).digest()
            entry = (data, digest)
            self._last_entry = entry
            return entry
        raw = bytes(data)
        digest = hashlib.blake2b(raw, digest_size=16).digest()
        return raw, digest

    def render_cover(
        self,
        image_bytes: bytes | bytearray | memoryview | None,
        width: int = 16,
        height: int = 8,
        capability: ColorCapability | None = None,
        *,
        theme: Theme | str | None = None,
    ) -> list[str]:
        """Render *image_bytes* into *height* ANSI lines of display width *width*.

        Uses an LRU cache keyed by ``(blake2b_digest, width, height, capability)``.
        Corrupt, empty, or unsupported image payloads fall back cleanly to
        :meth:`render_placeholder` without raising.
        """
        w = int(width)
        h = int(height)
        if w <= 0 or h <= 0:
            return []

        cap = self._resolve_capability(capability)
        if not isinstance(image_bytes, (bytes, bytearray, memoryview)) or len(image_bytes) == 0:
            return self.render_placeholder(w, h, theme=theme, capability=cap)

        raw, digest = self._digest_bytes(image_bytes)
        _tls.pending_bytes = raw
        try:
            rendered = _render_cover_cached(digest, w, h, cap)
        finally:
            _tls.pending_bytes = None

        if rendered is None:
            return self.render_placeholder(w, h, theme=theme, capability=cap)
        return list(rendered)

    def render_cover_from_file(
        self,
        path: str | Path,
        width: int = 16,
        height: int = 8,
        capability: ColorCapability | None = None,
        *,
        theme: Theme | str | None = None,
    ) -> list[str]:
        """Convenience wrapper that reads *path* and renders it (or placeholder on error)."""
        try:
            data = Path(path).read_bytes()
        except OSError:
            return self.render_placeholder(width, height, theme=theme, capability=capability)
        return self.render_cover(data, width, height, capability, theme=theme)

    def render_placeholder(
        self,
        width: int = 16,
        height: int = 8,
        theme: Theme | str | None = None,
        capability: ColorCapability | None = None,
    ) -> list[str]:
        """Render a tasteful styled vinyl/music-note placeholder of exact ``(width, height)``."""
        w = int(width)
        h = int(height)
        if w <= 0 or h <= 0:
            return []
        resolved_theme = self._resolve_theme(theme)
        cap = self._resolve_capability(capability)
        return list(_render_placeholder_cached(w, h, resolved_theme, cap))

    def clear_cache(self) -> None:
        """Clear both the cover art and placeholder LRU caches."""
        self._last_entry = None
        _render_cover_cached.cache_clear()
        _render_placeholder_cached.cache_clear()

    def cache_info(self) -> Any:
        """Return ``functools.lru_cache`` info for decoded album cover renders."""
        return _render_cover_cached.cache_info()
