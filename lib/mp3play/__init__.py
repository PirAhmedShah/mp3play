"""mp3play - high-performance modal terminal audio player."""

__version__ = "2.1.0"
__app_name__ = "mp3play"

__all__ = [
    "__version__",
    "__app_name__",
    "EQ_BAND_COUNT",
    "EQ_BAND_FREQS",
    "EQ_BAND_LABELS",
    "EQ_MIN_DB",
    "EQ_MAX_DB",
    "DEFAULT_SUPPORTED_EXTS",
    "RepeatMode",
    "PlayerMode",
    "ViewMode",
    "VisualizerStyle",
    "PlaybackStatus",
    "SortKey",
    "TrackMetadata",
    "Track",
    "LoopPoints",
    "Bookmark",
    "EqPreset",
    "BUILTIN_EQ_PRESETS",
    "AudioSettings",
    "SleepTimerState",
    "StatusMessage",
    "AppConfig",
    "PlayerSnapshot",
]

_MODEL_EXPORTS = frozenset(
    {
        "BUILTIN_EQ_PRESETS",
        "DEFAULT_SUPPORTED_EXTS",
        "EQ_BAND_COUNT",
        "EQ_BAND_FREQS",
        "EQ_BAND_LABELS",
        "EQ_MAX_DB",
        "EQ_MIN_DB",
        "AppConfig",
        "AudioSettings",
        "Bookmark",
        "EqPreset",
        "LoopPoints",
        "PlaybackStatus",
        "PlayerMode",
        "PlayerSnapshot",
        "RepeatMode",
        "SleepTimerState",
        "SortKey",
        "StatusMessage",
        "Track",
        "TrackMetadata",
        "ViewMode",
        "VisualizerStyle",
    }
)


def __getattr__(name: str):
    if name in _MODEL_EXPORTS:
        from . import models as _models

        value = getattr(_models, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _MODEL_EXPORTS)
