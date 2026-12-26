"""Offline SenseVoice-Small (INT8 ONNX) speech-to-text with on-demand download and sounddevice capture."""
import ctypes
from ctypes import wintypes
import logging
import os
from pathlib import Path
import re
import sys
import threading
import urllib.error
import urllib.request

import numpy as np

from .surround_sound import resample_audio


SAMPLE_RATE = 16000
MAX_RECORD_SECONDS = 45.0
MODEL_FILENAME = 'model.int8.onnx'
TOKENS_FILENAME = 'tokens.txt'
MIN_MODEL_BYTES = 100 * 1024 * 1024  # ~228 MB expected
MIN_TOKENS_BYTES = 50 * 1024         # ~310 KB expected

# Multi-mirror sources (ModelScope fastest in China, HF-Mirror & HuggingFace as fallbacks).
MIRROR_BASES = (
    'https://www.modelscope.cn/models/pengzhendong/sherpa-onnx-sense-voice-zh-en-ja-ko-yue/resolve/master',
    'https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main',
    'https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main',
)

_SPECIAL_TAG_RE = re.compile(r'<\|[^|<>]+\|>')


def bundled_model_dir():
    return Path(__file__).resolve().parents[1] / 'assets' / 'models' / 'sensevoice-small'


def default_model_dir(data_dir=None):
    bundled = bundled_model_dir()
    if is_model_ready(bundled):
        return bundled
    if data_dir is not None:
        return Path(data_dir) / 'models' / 'sensevoice-small'
    local_app = os.environ.get('LOCALAPPDATA')
    if local_app:
        return Path(local_app) / 'Momo' / 'MomoStudyPet' / 'models' / 'sensevoice-small'
    return Path.home() / '.momo-study-pet' / 'models' / 'sensevoice-small'


def is_model_ready(model_dir):
    directory = Path(model_dir)
    model_path = directory / MODEL_FILENAME
    tokens_path = directory / TOKENS_FILENAME
    try:
        return (
            model_path.is_file()
            and tokens_path.is_file()
            and model_path.stat().st_size >= MIN_MODEL_BYTES
            and tokens_path.stat().st_size >= MIN_TOKENS_BYTES
        )
    except OSError:
        return False


def _windows_safe_path(path):
    """Ensure C++ file loaders on Windows work even when the user profile contains Chinese characters."""
    text = str(Path(path).resolve())
    if sys.platform != 'win32' or text.isascii():
        return text
    try:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        get_short = kernel.GetShortPathNameW
        get_short.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        get_short.restype = wintypes.DWORD
        needed = get_short(text, None, 0)
        if needed > 0:
            buf = ctypes.create_unicode_buffer(needed)
            if get_short(text, buf, needed) > 0 and buf.value:
                return buf.value
    except Exception:
        pass
    return text


def clean_transcript(text):
    value = _SPECIAL_TAG_RE.sub('', str(text or ''))
    return ' '.join(value.split()).strip()


def prepare_audio_for_asr(chunks, sample_rate):
    """Concatenate recorded chunks, resample to 16 kHz mono float32, trim silence, and normalize."""
    if not chunks:
        return np.empty(0, dtype=np.float32), 0.0
    raw = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks])
    if raw.size == 0:
        return np.empty(0, dtype=np.float32), 0.0
    audio = resample_audio(raw, sample_rate, SAMPLE_RATE) if round(sample_rate) != SAMPLE_RATE else raw
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 0.002:
        return audio, peak

    # Trim long dead silence at start/end while preserving 250 ms speech padding.
    frame = 320  # 20 ms
    n_frames = audio.size // frame
    if n_frames > 10:
        energies = np.sqrt(np.mean(audio[:n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
        noise_floor = float(np.percentile(energies, 15))
        thresh = max(0.004, noise_floor * 2.5, peak * 0.04)
        active = np.where(energies >= thresh)[0]
        if active.size:
            pad = int(0.25 * SAMPLE_RATE)
            start = max(0, int(active[0]) * frame - pad)
            end = min(audio.size, int(active[-1] + 1) * frame + pad)
            audio = audio[start:end]

    # Gentle gain boost for quiet laptop microphones without clipping.
    if 0.004 < peak < 0.18:
        gain = min(8.0, 0.40 / peak)
        audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
    elif peak > 1.0:
        audio = np.clip(audio / peak, -1.0, 1.0).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32), peak


def _download_file(url, destination, *, min_bytes, progress_cb=None, cancel_event=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + '.tmp')
    req = urllib.request.Request(url, headers={'User-Agent': 'MomoStudyPet/1.0'})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            total = int(resp.headers.get('Content-Length') or 0)
            downloaded = 0
            with tmp.open('wb') as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError('DOWNLOAD_CANCELLED')
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total)
        if downloaded < min_bytes:
            raise ValueError(f'Downloaded file too small: {downloaded} bytes')
        tmp.replace(destination)
        return downloaded
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def download_sensevoice_model(target_dir, *, progress_cb=None, cancel_event=None, mirrors=MIRROR_BASES):
    """Download tokens.txt and model.int8.onnx into target_dir with mirror failover."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if is_model_ready(target_dir):
        if progress_cb:
            progress_cb(100, '离线语音模型已就绪')
        return target_dir

    files = (
        (TOKENS_FILENAME, MIN_TOKENS_BYTES, 0, 2),
        (MODEL_FILENAME, MIN_MODEL_BYTES, 2, 100),
    )
    last_error = None
    for mirror in mirrors:
        base = mirror.rstrip('/')
        try:
            for filename, min_bytes, pct_start, pct_end in files:
                dest = target_dir / filename
                if dest.is_file() and dest.stat().st_size >= min_bytes:
                    continue

                def on_chunk(done, total, _name=filename, _s=pct_start, _e=pct_end):
                    if not progress_cb:
                        return
                    if total > 0:
                        frac = min(1.0, done / total)
                        pct = int(_s + frac * (_e - _s))
                        mb_done = done / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        progress_cb(pct, f'正在下载离线语音模型（SenseVoice-Small）… {pct}%（{mb_done:.0f}/{mb_tot:.0f} MB）')
                    else:
                        mb_done = done / (1024 * 1024)
                        progress_cb(_s, f'正在下载离线语音模型（SenseVoice-Small）… 已下载 {mb_done:.1f} MB')

                _download_file(
                    f'{base}/{filename}',
                    dest,
                    min_bytes=min_bytes,
                    progress_cb=on_chunk,
                    cancel_event=cancel_event,
                )
            if is_model_ready(target_dir):
                if progress_cb:
                    progress_cb(100, '离线语音模型下载完成')
                return target_dir
        except InterruptedError:
            raise
        except Exception as exc:
            logging.warning('SenseVoice download mirror failed (%s): %s', base, exc)
            last_error = exc
            continue
    raise RuntimeError(f'离线语音模型下载失败，请检查网络后重试。（{last_error}）')


class SenseVoiceEngine:
    """Lazy-loaded, thread-safe SenseVoice-Small recognizer cached across turns."""

    def __init__(self, model_dir=None, *, num_threads=None):
        self.model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
        self.num_threads = num_threads or min(4, max(2, (os.cpu_count() or 2)))
        self._lock = threading.Lock()
        self._recognizer = None
        self._loaded_dir = None

    def ready(self):
        return is_model_ready(self.model_dir)

    def _ensure_recognizer(self):
        with self._lock:
            if self._recognizer is not None and self._loaded_dir == self.model_dir:
                return self._recognizer
            if not self.ready():
                raise FileNotFoundError('MODEL_MISSING')
            import sherpa_onnx
            model_path = _windows_safe_path(self.model_dir / MODEL_FILENAME)
            tokens_path = _windows_safe_path(self.model_dir / TOKENS_FILENAME)
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=model_path,
                tokens=tokens_path,
                num_threads=self.num_threads,
                language='auto',
                use_itn=True,
                provider='cpu',
            )
            self._loaded_dir = self.model_dir
            return self._recognizer

    def transcribe(self, samples_16k):
        audio = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
        if audio.size < int(0.12 * SAMPLE_RATE):
            return ''
        recognizer = self._ensure_recognizer()
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio.tolist())
        recognizer.decode_stream(stream)
        return clean_transcript(stream.result.text)

    def unload(self):
        with self._lock:
            self._recognizer = None
            self._loaded_dir = None


def _resolve_input_device(sd, preferred_name=''):
    """Pick preferred microphone if present, otherwise system default input device."""
    devices = sd.query_devices()
    if preferred_name:
        target = str(preferred_name).strip().lower()
        for idx, dev in enumerate(devices):
            if dev.get('max_input_channels', 0) > 0 and target in str(dev.get('name', '')).lower():
                return idx, dev
    raw_default = sd.default.device
    try:
        default_in = raw_default[0]
    except (TypeError, IndexError):
        default_in = raw_default
    if default_in is not None and 0 <= int(default_in) < len(devices):
        dev = devices[int(default_in)]
        if dev.get('max_input_channels', 0) > 0:
            return int(default_in), dev
    for idx, dev in enumerate(devices):
        if dev.get('max_input_channels', 0) > 0:
            return idx, dev
    return None, None


def open_input_stream(sd, callback, preferred_name=''):
    """Open a mono float32 InputStream trying 16 kHz first, then device native rate."""
    if sd is None:
        import sounddevice as sd
    dev_idx, dev_info = _resolve_input_device(sd, preferred_name)
    if dev_idx is None:
        raise RuntimeError('MICROPHONE_UNAVAILABLE')
    native_rate = int(round(float(dev_info.get('default_samplerate') or 48000)))
    candidates = [SAMPLE_RATE]
    if native_rate not in candidates and native_rate >= 8000:
        candidates.append(native_rate)
    for fallback in (48000, 44100):
        if fallback not in candidates:
            candidates.append(fallback)
    last_err = None
    for rate in candidates:
        try:
            stream = sd.InputStream(
                device=dev_idx,
                channels=1,
                samplerate=rate,
                dtype='float32',
                blocksize=int(rate * 0.05),
                callback=callback,
            )
            stream.start()
            return stream, rate
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f'MICROPHONE_UNAVAILABLE: {last_err}')
