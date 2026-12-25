"""Pillow-powered terminal album cover art renderer for mp3play.

Renders embedded album cover images into crisp Unicode half-block TrueColor /
xterm-256 ANSI art or ASCII luminance fallback art, with a styled vinyl
placeholder card when cover art is absent or corrupt.

Uses ``functools.lru_cache`` keyed by ``(blake2b_digest, width, height,
capability)`` so 15–30 FPS UI redraws perform zero repeated image decoding.
"""

from __future__ import annotations

import array
import functools
import hashlib
import io
import threading
from pathlib import Path
from typing import Any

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

# Lazy Pillow loader so importing mp3play.art (and rendering placeholders or
# running --no-art / --list) pays zero Pillow/NumPy import cost.
_PIL_LOCK = threading.Lock()
_PIL_LOADED: bool = False
_PIL_IMAGE: Any = None
_PIL_IMAGEOPS: Any = None

# Thread-local transport slot so the LRU cache key stores only the 16-byte
# blake2b digest rather than retaining megabytes of raw JPEG/PNG buffers.
_tls = threading.local()


def _load_pil() -> tuple[Any, Any]:
    global _PIL_LOADED, _PIL_IMAGE, _PIL_IMAGEOPS
    if _PIL_LOADED:
        return _PIL_IMAGE, _PIL_IMAGEOPS
    with _PIL_LOCK:
        if not _PIL_LOADED:
            try:
                from PIL import Image, ImageOps

                _PIL_IMAGE = Image
                _PIL_IMAGEOPS = ImageOps
            except Exception:  # pragma: no cover - optional Pillow missing
                _PIL_IMAGE = None
                _PIL_IMAGEOPS = None
            _PIL_LOADED = True
        return _PIL_IMAGE, _PIL_IMAGEOPS


def _decode_and_resize(raw_bytes: bytes, width: int, height: int) -> bytes | None:
    """Decode *raw_bytes* with Pillow and center-crop/resize to flat RGB bytes."""
    image_mod, imageops_mod = _load_pil()
    if image_mod is None or imageops_mod is None:
        return None
    target_w = width
    target_h = height * 2
    target_size = (target_w, target_h)
    expected_len = target_w * target_h * 3
    try:
        with image_mod.open(io.BytesIO(raw_bytes)) as img:
            try:
                img = imageops_mod.exif_transpose(img)
            except Exception:
                pass

            mode = img.mode
            # Scale 16-bit grayscale images down to 8-bit instead of letting
            # Pillow's convert("RGB") clamp all values > 255 to solid white.
            if mode.startswith("I;16"):
                vals = array.array("i")
                vals.frombytes(img.convert("I").tobytes())
                trns = img.info.get("transparency")
                scaled_bytes = bytes((v >> 8) & 0xFF for v in vals)
                if isinstance(trns, int):
                    l_img = image_mod.frombytes("L", img.size, scaled_bytes)
                    a_img = image_mod.frombytes(
                        "L", img.size, bytes(0 if v == trns else 255 for v in vals)
                    )
                    rgba = image_mod.merge("RGBA", (l_img, l_img, l_img, a_img))
                    bg = image_mod.new("RGBA", rgba.size, (*_ALPHA_BG_RGB, 255))
                    rgb = image_mod.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb = image_mod.frombytes("L", img.size, scaled_bytes).convert("RGB")
            # Composite transparent images (RGBA/LA/PA/RGBa or PNG tRNS chunk)
            # cleanly onto a dark neutral backing.
            elif mode in ("RGBA", "LA", "PA", "RGBa") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                bg = image_mod.new("RGBA", rgba.size, (*_ALPHA_BG_RGB, 255))
                rgb = image_mod.alpha_composite(bg, rgba).convert("RGB")
            elif mode != "RGB":
                rgb = img.convert("RGB")
            else:
                rgb = img

            fitted = imageops_mod.fit(
                rgb,
                target_size,
                method=image_mod.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
            raw_rgb = fitted.tobytes()
            if len(raw_rgb) != expected_len:
                return None
            return raw_rgb
    except Exception:
        return None


def _render_pixels_truecolor(
    raw_rgb: bytes, width: int, height: int
) -> tuple[str, ...]:
    """Render flat ``H*2 * W * 3`` RGB bytes as 24-bit half-block ANSI lines."""
    stride = width * 3
    lines: list[str] = []
    half_blk = UPPER_HALF_BLOCK

    for row in range(height):
        top_start = (row * 2) * stride
        bot_start = top_start + stride
        top = raw_rgb[top_start:bot_start]
        bot = raw_rgb[bot_start : bot_start + stride]

        parts: list[str] = []
        append = parts.append
        prev_top: tuple[int, int, int] | None = None
        prev_bot: tuple[int, int, int] | None = None

        for tr, tg, tb, br, bg, bb in zip(
            top[0::3], top[1::3], top[2::3], bot[0::3], bot[1::3], bot[2::3]
        ):
            cur_top = (tr, tg, tb)
            cur_bot = (br, bg, bb)

            if cur_top != prev_top:
                if cur_bot != prev_bot:
                    append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m{half_blk}")
                    prev_bot = cur_bot
                else:
                    append(f"\x1b[38;2;{tr};{tg};{tb}m{half_blk}")
                prev_top = cur_top
            elif cur_bot != prev_bot:
                append(f"\x1b[48;2;{br};{bg};{bb}m{half_blk}")
                prev_bot = cur_bot
            else:
                append(half_blk)

        append(ANSI_RESET)
        lines.append("".join(parts))

    return tuple(lines)


def _render_pixels_ansi256(
    raw_rgb: bytes, width: int, height: int
) -> tuple[str, ...]:
    """Render flat ``H*2 * W * 3`` RGB bytes as xterm-256 half-block ANSI lines."""
    stride = width * 3
    lines: list[str] = []
    half_blk = UPPER_HALF_BLOCK
    to_x256 = rgb_to_xterm256

    for row in range(height):
        top_start = (row * 2) * stride
        bot_start = top_start + stride
        top = raw_rgb[top_start:bot_start]
        bot = raw_rgb[bot_start : bot_start + stride]

        parts: list[str] = []
        append = parts.append
        prev_fg: int = -1
        prev_bg: int = -1

        for tr, tg, tb, br, bg, bb in zip(
            top[0::3], top[1::3], top[2::3], bot[0::3], bot[1::3], bot[2::3]
        ):
            fg = to_x256(tr, tg, tb)
            bg_c = to_x256(br, bg, bb)

            if fg != prev_fg:
                if bg_c != prev_bg:
                    append(f"\x1b[38;5;{fg};48;5;{bg_c}m{half_blk}")
                    prev_bg = bg_c
                else:
                    append(f"\x1b[38;5;{fg}m{half_blk}")
                prev_fg = fg
            elif bg_c != prev_bg:
                append(f"\x1b[48;5;{bg_c}m{half_blk}")
                prev_bg = bg_c
            else:
                append(half_blk)

        append(ANSI_RESET)
        lines.append("".join(parts))

    return tuple(lines)


def _render_pixels_ascii(
    raw_rgb: bytes,
    width: int,
    height: int,
    *,
    colored_ansi16: bool,
) -> tuple[str, ...]:
    """Render flat ``H*2 * W * 3`` RGB bytes as ASCII luminance art."""
    stride = width * 3
    ramp = ASCII_LUMINANCE_RAMP
    ramp_max = len(ramp) - 1
    lum_scale = len(ramp) / 256.0
    lines: list[str] = []

    if not colored_ansi16:
        for row in range(height):
            top_start = (row * 2) * stride
            bot_start = top_start + stride
            top = raw_rgb[top_start:bot_start]
            bot = raw_rgb[bot_start : bot_start + stride]
            chars: list[str] = []
            append = chars.append
            for tr, tg, tb, br, bg, bb in zip(
                top[0::3], top[1::3], top[2::3], bot[0::3], bot[1::3], bot[2::3]
            ):
                # Rec. 601 luminance of averaged vertical pixel pair
                lum = 0.1495 * (tr + br) + 0.2935 * (tg + bg) + 0.057 * (tb + bb)
                idx = int(lum * lum_scale)
                if idx > ramp_max:
                    idx = ramp_max
                elif idx < 0:
                    idx = 0
                append(ramp[idx])
            lines.append("".join(chars))
        return tuple(lines)

    to_a16 = rgb_to_ansi16
    for row in range(height):
        top_start = (row * 2) * stride
        bot_start = top_start + stride
        top = raw_rgb[top_start:bot_start]
        bot = raw_rgb[bot_start : bot_start + stride]
        parts: list[str] = []
        append = parts.append
        prev_code: int = -1

        for tr, tg, tb, br, bg, bb in zip(
            top[0::3], top[1::3], top[2::3], bot[0::3], bot[1::3], bot[2::3]
        ):
            r_sum = tr + br
            g_sum = tg + bg
            b_sum = tb + bb
            lum = 0.1495 * r_sum + 0.2935 * g_sum + 0.057 * b_sum
            idx = int(lum * lum_scale)
            if idx > ramp_max:
                idx = ramp_max
            elif idx < 0:
                idx = 0
            ch = ramp[idx]
            code = to_a16((r_sum + 1) >> 1, (g_sum + 1) >> 1, (b_sum + 1) >> 1)
            if code != prev_code:
                append(f"\x1b[{code}m{ch}")
                prev_code = code
            else:
                append(ch)

        append(ANSI_RESET)
        lines.append("".join(parts))

    return tuple(lines)


@functools.lru_cache(maxsize=16)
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

    raw_rgb = _decode_and_resize(raw_bytes, width, height)
    if raw_rgb is None:
        return None

    if capability == ColorCapability.TRUECOLOR:
        return _render_pixels_truecolor(raw_rgb, width, height)
    if capability == ColorCapability.ANSI256:
        return _render_pixels_ansi256(raw_rgb, width, height)
    if capability == ColorCapability.ANSI16:
        return _render_pixels_ascii(raw_rgb, width, height, colored_ansi16=True)
    return _render_pixels_ascii(raw_rgb, width, height, colored_ansi16=False)


@functools.lru_cache(maxsize=32)
def _get_placeholder_palette(
    theme: Theme, capability: ColorCapability
) -> tuple[
    tuple[str, str],
    tuple[str, str],
    tuple[str, str],
    tuple[str, str],
    tuple[str, str],
    tuple[str, str],
    tuple[str, str],
    tuple[str, str],
]:
    """Pre-resolve the 8 ANSI (prefix, suffix) style pairs for a placeholder theme."""
    if capability == ColorCapability.NONE:
        empty = ("", "")
        return (empty, empty, empty, empty, empty, empty, empty, empty)
    engine = StyleEngine(theme, capability)
    bg = theme.surface

    def _pair(fg_c: str, bg_c: str, bold: bool = False) -> tuple[str, str]:
        sample = engine.paint("\x00", fg=fg_c, bg=bg_c, bold=bold)
        pre, _, suf = sample.partition("\x00")
        return pre, suf

    return (
        _pair(theme.border, bg),            # 0: border
        _pair(theme.accent, theme.highlight_bg, True),   # 1: note accent bold
        _pair(theme.primary, theme.highlight_bg, True),  # 2: note primary bold
        _pair(theme.primary, theme.highlight_bg),        # 3: label disc
        _pair(theme.primary, bg),           # 4: ring
        _pair(theme.secondary, bg),         # 5: sheen
        _pair(theme.muted, bg),             # 6: vinyl outer
        _pair(theme.text_dim, bg),          # 7: vinyl inner / bg
    )


@functools.lru_cache(maxsize=16)
def _render_placeholder_cached(
    width: int,
    height: int,
    theme: Theme,
    capability: ColorCapability,
) -> tuple[str, ...]:
    """Build a styled vinyl / music-note placeholder card of exact ``(width, height)``."""
    colored = capability != ColorCapability.NONE

    # Very compact cards: padded tile with centered music note.
    if width < 6 or height < 4:
        engine = StyleEngine(theme, capability)
        bg = theme.surface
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

    palette = _get_placeholder_palette(theme, capability)
    inner_w = width - 2
    inner_h = height - 2
    cx = (inner_w - 1) * 0.5
    cy = (inner_h - 1) * 0.5
    # Terminal cells are roughly 1:2 (width:height), so scale axes to form a visual circle.
    inv_rx = 1.0 / max(1.0, min(inner_w * 0.44, inner_h * 0.92))
    inv_ry = 1.0 / max(1.0, min(inner_h * 0.44, inner_w * 0.24))

    two_note = inner_w >= 10 and inner_w % 2 == 0
    center_x = (inner_w // 2 - 1) if two_note else (inner_w // 2)
    center_y = (inner_h - 1) // 2

    # Precompute horizontal normalized coords once across all rows.
    nx_vals = [(x - cx) * inv_rx for x in range(inner_w)]
    nx2_vals = [nx * nx for nx in nx_vals]

    lines = []
    b_pre, b_suf = palette[0]
    top_border = f"{b_pre}╭{'─' * inner_w}╮{b_suf}"
    if colored and not top_border.endswith(ANSI_RESET):
        top_border += ANSI_RESET
    lines.append(top_border)

    # Squared distance thresholds matching 0.40, 0.50, 0.84, 0.86, 0.96.
    d2_label = 0.16
    d2_ring = 0.25
    d2_edge = 0.7056
    d2_sheen = 0.7396
    d2_vinyl = 0.9216

    for y in range(inner_h):
        ny = (y - cy) * inv_ry
        ny2 = ny * ny
        is_center_y = y == center_y

        row_parts: list[str] = []
        run_style = 0
        run_chars: list[str] = ["│"]

        for x in range(inner_w):
            if is_center_y and two_note and x == center_x:
                ch, st = "♪", 1
            elif is_center_y and two_note and x == center_x + 1:
                ch, st = "♫", 2
            elif is_center_y and not two_note and x == center_x:
                ch, st = "♫", 1
            else:
                dist2 = nx2_vals[x] + ny2
                if dist2 <= d2_label:
                    ch, st = " ", 3
                elif dist2 <= d2_ring:
                    ch, st = "·", 4
                elif dist2 <= d2_vinyl:
                    diag = nx_vals[x] + ny
                    if -0.95 <= diag <= -0.25 and dist2 <= d2_sheen:
                        ch, st = "▒", 5
                    elif dist2 >= d2_edge:
                        ch, st = "░", 6
                    else:
                        ch, st = "░", 7
                else:
                    ch, st = " ", 7

            if st == run_style:
                run_chars.append(ch)
            else:
                pre, suf = palette[run_style]
                row_parts.append(f"{pre}{''.join(run_chars)}{suf}")
                run_style = st
                run_chars = [ch]

        if run_style == 0:
            run_chars.append("│")
            row_parts.append(f"{b_pre}{''.join(run_chars)}{b_suf}")
        else:
            pre, suf = palette[run_style]
            row_parts.append(f"{pre}{''.join(run_chars)}{suf}")
            row_parts.append(f"{b_pre}│{b_suf}")

        row = "".join(row_parts)
        if colored and not row.endswith(ANSI_RESET):
            row += ANSI_RESET
        lines.append(row)

    bot_border = f"{b_pre}╰{'─' * inner_w}╯{b_suf}"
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
