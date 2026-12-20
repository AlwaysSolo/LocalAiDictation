"""Audio input device discovery and hardware-aware microphone selection."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


class AudioDeviceError(RuntimeError):
    """Raised when no usable microphone device is available or opening fails."""


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata describing a Windows audio capture endpoint."""

    index: int
    name: str
    hostapi: str
    max_input_channels: int
    default_samplerate: float
    is_default: bool = False
    is_virtual: bool = False
    is_bluetooth_hfp: bool = False
    is_mapper: bool = False


_MAPPER_PATTERNS = (
    "microsoft sound mapper",
    "primary sound capture driver",
)

_VIRTUAL_PATTERNS = (
    "virtual",
    "voice changer",
    "vb-audio",
    "vb-cable",
    "cable output",
    "voicemeeter",
    "stereo mix",
    "nvidia broadcast",
    "obs ",
    "mfdriver",
)

_BLUETOOTH_PATTERNS = (
    "hands-free",
    "bthhfenum",
    "hfp",
    "ag audio",
)

_HOSTAPI_PRIORITY = {
    "MME": 0,
    "Windows DirectSound": 1,
    "Windows WASAPI": 2,
    "Windows WDM-KS": 9,
}

_PAREN_RE = re.compile(r"\(([^()]+)\)")


def _is_mapper_name(name: str) -> bool:
    lowered = name.lower()
    return any(pat in lowered for pat in _MAPPER_PATTERNS)


def _is_virtual_name(name: str) -> bool:
    lowered = name.lower()
    return any(pat in lowered for pat in _VIRTUAL_PATTERNS)


def _extract_bluetooth_tokens(raw_devices: Sequence[dict[str, Any]]) -> set[str]:
    """Identify Bluetooth headset names dynamically from HFP/bthhfenum entries."""
    tokens: set[str] = set()
    for dev in raw_devices:
        name = str(dev.get("name", ""))
        lowered = name.lower()
        if any(pat in lowered for pat in _BLUETOOTH_PATTERNS):
            for match in _PAREN_RE.findall(name):
                token = match.strip().lower()
                # Ignore generic Windows driver tokens.
                if token and len(token) >= 4 and "system32" not in token and "drivers" not in token:
                    tokens.add(token)
    return tokens


def _is_bluetooth_hfp_name(name: str, bt_tokens: set[str]) -> bool:
    lowered = name.lower()
    if any(pat in lowered for pat in _BLUETOOTH_PATTERNS):
        return True
    if "headset" in lowered:
        return True
    return any(token in lowered for token in bt_tokens)


def _default_input_index(sd_module: Any) -> int | None:
    try:
        default_pair = sd_module.default.device
        if isinstance(default_pair, (list, tuple)) and len(default_pair) >= 1:
            idx = default_pair[0]
            return int(idx) if idx is not None and int(idx) >= 0 else None
        if isinstance(default_pair, int) and default_pair >= 0:
            return default_pair
    except Exception:
        return None
    return None


def list_input_devices(
    *,
    raw_devices: Sequence[dict[str, Any]] | None = None,
    hostapis: Sequence[dict[str, Any]] | None = None,
    default_input_index: int | None = None,
) -> list[AudioDeviceInfo]:
    """Enumerate all audio capture devices with classification flags."""
    if raw_devices is None or hostapis is None:
        try:
            import sounddevice as sd

            raw_devices = raw_devices if raw_devices is not None else sd.query_devices()
            hostapis = hostapis if hostapis is not None else sd.query_hostapis()
            if default_input_index is None:
                default_input_index = _default_input_index(sd)
        except Exception as exc:
            raise AudioDeviceError(f"Failed to enumerate audio input devices: {exc}") from exc

    bt_tokens = _extract_bluetooth_tokens(raw_devices)
    result: list[AudioDeviceInfo] = []

    for index, dev in enumerate(raw_devices):
        max_in = int(dev.get("max_input_channels", 0) or 0)
        if max_in <= 0:
            continue

        name = str(dev.get("name", "")).strip()
        hostapi_idx = int(dev.get("hostapi", -1))
        if 0 <= hostapi_idx < len(hostapis):
            hostapi_name = str(hostapis[hostapi_idx].get("name", "Unknown"))
        else:
            hostapi_name = "Unknown"

        default_sr = float(dev.get("default_samplerate", 16000.0) or 16000.0)
        result.append(
            AudioDeviceInfo(
                index=index,
                name=name,
                hostapi=hostapi_name,
                max_input_channels=max_in,
                default_samplerate=default_sr,
                is_default=(default_input_index == index),
                is_virtual=_is_virtual_name(name),
                is_bluetooth_hfp=_is_bluetooth_hfp_name(name, bt_tokens),
                is_mapper=_is_mapper_name(name),
            )
        )

    return result


def _candidate_sort_key(device: AudioDeviceInfo) -> tuple[int, int, int, int, int, int, str]:
    """Lower tuple wins: prefer real USB/hardware mics on MME/DS/WASAPI."""
    is_wdmks = 1 if device.hostapi == "Windows WDM-KS" else 0
    is_usb = 0 if "usb" in device.name.lower() else 1
    api_rank = _HOSTAPI_PRIORITY.get(device.hostapi, 5)
    return (
        1 if device.is_mapper else 0,
        1 if device.is_virtual else 0,
        1 if device.is_bluetooth_hfp else 0,
        is_wdmks,
        is_usb,
        api_rank,
        device.name.lower(),
    )


def select_preferred_input_device(
    devices: Sequence[AudioDeviceInfo],
    *,
    preferred_name: str | None = None,
    preferred_hostapi: str | None = None,
    preferred_index: int | None = None,
) -> AudioDeviceInfo:
    """Choose the best microphone device preferring stable ``(name, hostapi)`` matching.

    Windows can reorder numeric audio device indices between runs, so ``preferred_name``
    + ``preferred_hostapi`` are resolved before falling back to ``preferred_index``.
    """
    if not devices:
        raise AudioDeviceError("No audio input devices found.")

    if preferred_name:
        name_needle = preferred_name.strip().lower()
        api_needle = preferred_hostapi.strip().lower() if preferred_hostapi else None
        exact_name_matches = [dev for dev in devices if dev.name.strip().lower() == name_needle]
        substr_matches = exact_name_matches or [dev for dev in devices if name_needle in dev.name.lower()]
        if substr_matches:
            if api_needle:
                api_matches = [
                    dev for dev in substr_matches if dev.hostapi.strip().lower() == api_needle
                    or api_needle in dev.hostapi.lower()
                ]
                if api_matches:
                    return sorted(api_matches, key=_candidate_sort_key)[0]
            return sorted(substr_matches, key=_candidate_sort_key)[0]

    if preferred_index is not None:
        for dev in devices:
            if dev.index == preferred_index:
                return dev
        raise AudioDeviceError(f"Audio input device index {preferred_index} not found.")

    # Auto-selection: pick best non-virtual, non-BT-HFP hardware microphone.
    ranked = sorted(devices, key=_candidate_sort_key)
    return ranked[0]
