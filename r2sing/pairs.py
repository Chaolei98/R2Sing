"""Discover the Chinese and English GTSinger pairs used to estimate the prior."""

from collections.abc import Iterator
from pathlib import Path


def _recordings(folder: Path) -> dict[str, Path]:
    """Index GTSinger WAV recordings by segment ID, skipping annotations."""
    return {
        path.stem: path
        for path in sorted(folder.iterdir())
        if path.suffix.lower() == ".wav" and path.is_file()
    }


def iter_pairs(root: Path) -> Iterator[tuple[str, Path, Path]]:
    """Yield speaker, speech WAV and singing WAV in the original extraction order.

    The root must contain both Chinese and English. Each matching take, including
    Control_Group, counts separately even when it shares a speech recording.
    Unpaired segment IDs are ignored. Empty language subsets raise ValueError.
    """
    languages = (root / "Chinese", root / "English")
    for language in languages:
        if not language.is_dir():
            raise FileNotFoundError(f"Missing GTSinger language directory: {language}")

    for language in languages:
        found = False
        for speech_dir in sorted(language.glob("*/*/*/Paired_Speech_Group")):
            speaker = speech_dir.parents[2].name
            speech = _recordings(speech_dir)
            for group in sorted(speech_dir.parent.glob("*_Group")):
                if group == speech_dir or not group.is_dir():
                    continue
                singing = _recordings(group)
                for segment, speech_path in speech.items():
                    if segment in singing:
                        found = True
                        yield speaker, speech_path, singing[segment]
        if not found:
            raise ValueError(f"No matching speech and singing WAVs in {language}")
