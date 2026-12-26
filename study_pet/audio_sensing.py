"""Opt-in, local microphone analysis for a conservative sigh candidate.

Raw audio lives briefly in bounded capture buffers and is never persisted.
The detector classifies sounds, not the user's emotion or need for help.
"""
from dataclasses import dataclass
import math
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal, Slot


from .surround_sound import (
    MODEL_PATH as SURROUND_MODEL_PATH,
    SurroundSound,
    event_score,
    resample_audio,
)


MODEL_PATH = Path(__file__).resolve().parents[1] / 'assets' / 'models' / 'yamnet.tflite'
WINDOW_SECONDS = 0.975
COMPETING_LABELS = (
    'Speech', 'Child speech, kid speaking', 'Speech synthesizer',
    'Hubbub, speech noise, speech babble', 'Singing', 'Music',
    'Breathing', 'Wheeze', 'Snoring', 'Sniff', 'Cough', 'Throat clearing',
    'Sneeze', 'Laughter', 'Computer keyboard', 'Wind', 'Silence',
)
STRONG_COMPETITORS = tuple(label for label in COMPETING_LABELS if label not in
    {'Breathing', 'Wheeze', 'Sniff', 'Wind', 'Silence'})
HOP_SECONDS = 0.25


@dataclass(frozen=True)
class AudioCueEvent:
    kind: str
    timestamp: float
    score: float
    acoustic_ok: bool = True
    playback_active: bool = False
    source: str = 'yamnet'


@dataclass(frozen=True)
class SighCandidate:
    kind = 'sigh'
    timestamp: float
    score: float
    acoustic_ok: bool = True
    playback_active: bool = False
    source: str = 'model'


@dataclass(frozen=True)
class AcousticCue:
    rms: float
    crest_factor: float
    zcr: float
    spectral_flatness: float
    breath_like: bool


def acoustic_sigh_profile(samples, rate, noise_floor=0.003):
    """Cheap physical rejection; the classifier still decides what sound it is."""
    x=np.asarray(samples,dtype=np.float32).reshape(-1)
    if not x.size or rate<=0 or not np.isfinite(x).all():return AcousticCue(0.,0.,0.,0.,False)
    rms=float(np.sqrt(np.mean(x*x)));crest=float(np.max(np.abs(x))/max(rms,1e-8))
    zcr=float(np.mean(np.signbit(x[1:])!=np.signbit(x[:-1]))) if x.size>1 else 0.
    spectrum=np.abs(np.fft.rfft(x*np.hanning(x.size)))**2
    freq=np.fft.rfftfreq(x.size,1/rate)
    band=spectrum[(freq>=500)&(freq<=3500)]
    flatness=float(np.exp(np.mean(np.log(band+1e-12)))/(np.mean(band)+1e-12)) if band.size else 0.
    okay=(usable_signal(x) and rms>=max(0.003,noise_floor*1.5) and crest<=9.
          and 0.015<=zcr<=0.7 and flatness>=0.025)
    return AcousticCue(rms,crest,zcr,flatness,bool(okay))


def usable_signal(samples):
    """Discard silence, negligible variation, and saturated PCM."""
    return (samples.size > 0 and np.isfinite(samples).all()
            and np.std(samples) >= 0.003
            and np.mean(np.abs(samples) >= 0.995) < 0.025)


class SighGate:
    """Require overlapping confirmations and deduplicate sustained sounds."""

    def __init__(self):
        self._previous = None
        self._last_emission = -math.inf
        self._in_event = False

    def interrupt(self):
        self._previous = None
        self._in_event = False

    def observe(self, scores, timestamp, *, acoustic=None, playback_active=False, sensitivity='balanced'):
        score = scores.get('Sigh', 0.0)
        strong=max(scores.get(label,0.) for label in STRONG_COMPETITORS)
        breathing=scores.get('Breathing',0.)
        if acoustic is not None and not acoustic.breath_like:
            self.interrupt();return None
        if playback_active:
            positive=score>=0.65 and score>=strong+0.22 and score>=breathing+0.05
        elif sensitivity=='sensitive' and acoustic is not None:
            positive=(score>=0.32 and score+0.35*breathing>=0.48
                      and score>=strong+0.12)
        elif sensitivity=='conservative':
            positive=score>=0.55 and score>=max(strong,breathing)+0.18
        elif acoustic is not None:
            positive=(score>=0.43 and score>=strong+0.12
                      and score+0.2*breathing>=0.50)
        else:
            positive=score>=0.45 and score>=strong+0.12 and score>=breathing+0.12
        if not (positive and score<=1.0):
            self.interrupt()
            return None
        previous = self._previous
        self._previous = SighCandidate(timestamp, score)
        if previous is None or not 0 < timestamp - previous.timestamp <= 1.2:
            self._in_event = False
            return None
        if self._in_event:
            return None
        self._in_event = True
        if timestamp - self._last_emission >= 15.0:
            self._last_emission = timestamp
            return SighCandidate(timestamp, min(score, previous.score),True,playback_active)
        return None


class YAMNet:
    window_seconds = WINDOW_SECONDS
    hop_seconds = HOP_SECONDS

    def __init__(self, model_path=MODEL_PATH):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.audio import AudioClassifier, AudioClassifierOptions
        from mediapipe.tasks.python.components.containers.audio_data import AudioData

        self._audio_data = AudioData
        options = AudioClassifierOptions(
            base_options=BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            category_allowlist=['Sigh', *COMPETING_LABELS],
        )
        self._classifier = AudioClassifier.create_from_options(options)

    def scores(self, samples, rate):
        audio = self._audio_data.create_from_array(samples, rate)
        results = self._classifier.classify(audio)
        if not results or not results[0].classifications:
            return {}
        return {category.category_name: category.score
                for category in results[0].classifications[0].categories}

    def close(self):
        self._classifier.close()


NVV_MODEL_PATH = MODEL_PATH.with_name('nvv-multiclass.onnx')
NVV_LABELS = {'Sneeze': 'sneeze', 'Cough': 'cough', 'Throat clearing': 'cough', 'Laughter': 'laughter'}


def vocal_envelope(samples, rate):
    """Require sustained energy in consecutive 20 ms frames, rejecting isolated clicks."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    width = max(1, round(rate * .02))
    if rate <= 0 or x.size < 5 * width or not usable_signal(x):
        return False
    blocks = x[:x.size // width * width].reshape(-1, width)
    levels = np.sqrt(np.mean(blocks ** 2, axis=1))
    active = levels >= max(.004, float(levels.max()) * .18)
    if np.max(np.convolve(active, np.ones(5), 'valid')) < 5:
        return False
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    hz = np.fft.rfftfreq(len(x), 1 / rate)
    return bool(spectrum[(hz >= 100) & (hz <= 5500)].sum() > spectrum.sum() * .40)


class NVVGate:
    def __init__(self):
        self.last = {}

    def observe(self, scores, timestamp, *, acoustic_ok, playback_active=False, source='yamnet'):
        if not acoustic_ok or not math.isfinite(timestamp):
            return None
        label = max(NVV_LABELS, key=lambda key: scores.get(key, 0.))
        kind, score = NVV_LABELS[label], float(scores.get(label, 0.))
        noise = max(scores.get(key, 0.) for key in ('Computer keyboard', 'Mouse click', 'Typing',
                    'Speech', 'Singing', 'Music', 'Silence'))
        if not (max(.82 if playback_active else .48, noise + .18) <= score <= 1):
            return None
        if timestamp - self.last.get(kind, -math.inf) < (1.5 if kind == 'cough' else 4):
            return None
        self.last[kind] = timestamp
        return AudioCueEvent(kind, timestamp, score, True, playback_active, source)


class NVVDetector:
    """Optional CPU ONNX waveform [1,N] at 16 kHz, probabilities [...,4]
    in sigh/sneeze/cough/laughter order. A fifth trailing yawn class is ignored.
    Recheck the model on file changes. Fail back to bundled YAMNet on errors.
    """
    def __init__(self, path=NVV_MODEL_PATH, yamnet=None):
        self.path = Path(path)
        self.yamnet = yamnet
        self.owns_model = yamnet is None
        self.session = self.revision = None
        self.gate = NVVGate()
        self.last_sigh = -math.inf

    def _custom(self, window, rate):
        try:
            stamp = self.path.stat().st_mtime_ns
        except OSError:
            self.session = self.revision = None
            return None
        if stamp != self.revision:
            self.revision, self.session = stamp, None
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.session = ort.InferenceSession(str(self.path), opts, providers=['CPUExecutionProvider'])
        if self.session is None:
            return None
        spec = self.session.get_inputs()[0]
        x = resample_audio(window, rate)
        size = spec.shape[-1]
        if isinstance(size, int) and 0 < size <= 128000:
            x = np.pad(x[-size:], (max(0, size-len(x)), 0))
        out = np.asarray(self.session.run(None, {spec.name: x[None]})[0])
        if out.shape[-1] not in (4, 5) or not np.isfinite(out).all():
            raise ValueError('invalid NVV model output')
        scores = out.reshape(-1, out.shape[-1]).max(axis=0)
        return dict(zip(('Sigh', 'Sneeze', 'Cough', 'Laughter'), scores))

    def detect(self, window, rate, timestamp, playback_active=False):
        clip = window[-round(rate * WINDOW_SECONDS):]
        if not vocal_envelope(clip, rate):
            return None
        try:
            scores = self._custom(window, rate)
        except Exception:
            self.session = None
            scores = None
        source = 'nvv'
        if scores is None:
            source = 'yamnet'
            try:
                if self.yamnet is None:
                    self.yamnet = YAMNet()
                scores = self.yamnet.scores(clip, rate)
            except (OSError, ImportError, RuntimeError, ValueError):
                return None
        elif (scores['Sigh'] >= (.85 if playback_active else .6) and scores['Sigh'] == max(scores.values())
              and timestamp - self.last_sigh >= 15 and acoustic_sigh_profile(window, rate).breath_like):
            self.last_sigh = timestamp
            return AudioCueEvent('sigh', timestamp, float(scores['Sigh']), True, playback_active, source)
        return self.gate.observe(scores, timestamp, acoustic_ok=True, playback_active=playback_active, source=source)

    def close(self):
        if self.owns_model and self.yamnet is not None:
            self.yamnet.close()
        self.session = None


class LiveSighDetector:
    """Use the trained ONNX when installed; existing installs keep their bundled detector."""

    def __init__(self):
        self.surround = SURROUND_MODEL_PATH.is_file()
        self.model = SurroundSound() if self.surround else YAMNet()
        self.gate = SighGate()
        self.last_event = -math.inf
        self.noise_floor = .003

    def detect(self, window, rate, timestamp, sensitivity, playback_active=False, *,
               personal_sigh=None, on_window=None):
        if self.surround:
            cooldown = max(0., 15 - (timestamp - self.last_event))
            if cooldown and on_window is None:
                return None
            threshold = self.model.thresholds[sensitivity]
            if playback_active:
                threshold = max(.65, (1 + threshold) / 2)
            use_personal = (
                personal_sigh is not None and getattr(personal_sigh, 'use_embedding', False)
                and bool(personal_sigh.templates)
            )
            personal_threshold = personal_sigh.threshold_for(sensitivity) if use_personal else None
            if not usable_signal(window):
                if on_window:
                    on_window(None, threshold, None, cooldown, None, personal_threshold, False)
                return None
            if getattr(self.model, 'has_embedding', False) is True:
                frames, frame_embeddings, clip = self.model.analyze(window, rate)
            else:
                frames, frame_embeddings, clip = self.model.scores(window, rate), None, None
            score = event_score(frames, threshold)
            personal_score = None
            personal_matched = False
            if use_personal and frame_embeddings is not None and not playback_active:
                personal_score = personal_sigh.best_similarity(clip, frame_embeddings=frame_embeddings)
                personal_matched = personal_score is not None and personal_score >= personal_threshold
            if on_window:
                on_window(
                    float(frames.max()), threshold, score, cooldown,
                    personal_score, personal_threshold, personal_matched,
                )
            if not cooldown:
                if score is not None:
                    self.last_event = timestamp
                    return SighCandidate(timestamp, score, True, playback_active)
                if personal_matched:
                    self.last_event = timestamp
                    return SighCandidate(timestamp, personal_score, True, playback_active, source='personal')
            return None

        acoustic = acoustic_sigh_profile(window, rate, self.noise_floor)
        if acoustic.rms < max(.03, self.noise_floor * 2) and acoustic.crest_factor < 6:
            self.noise_floor = .98 * self.noise_floor + .02 * max(.001, acoustic.rms)
        scores = self.model.scores(window, rate) if acoustic.breath_like else {}
        return self.gate.observe(scores, timestamp, acoustic=acoustic,
                                 playback_active=playback_active, sensitivity=sensitivity)


def microphone_choices(sd):
    """Use endpoint names rather than unstable PortAudio indexes in preferences."""
    apis = sd.query_hostapis()
    choices = {}
    for index, device in enumerate(sd.query_devices()):
        if device['max_input_channels'] and apis[device['hostapi']]['name'] == 'Windows WASAPI':
            choices.setdefault(device['name'], index)
    return choices


def microphone_index(sd, name):
    if not name:
        return None
    index = microphone_choices(sd).get(name)
    if index is None:
        raise ValueError('所选麦克风已断开，请在陪伴设置中重新选择输入设备。')
    return index


def _input_format(sounddevice, index=None):
    device = sounddevice.query_devices(index, kind='input')
    rate = round(device['default_samplerate'])
    channels = min(2, device['max_input_channels'])
    for candidate_rate, candidate_channels in dict.fromkeys(((16000, 1), (rate, 1), (rate, channels))):
        try:
            sounddevice.check_input_settings(device=index, channels=candidate_channels, dtype='float32',
                                             samplerate=candidate_rate)
        except sounddevice.PortAudioError:
            continue
        return candidate_rate, candidate_channels
    raise RuntimeError('Unsupported microphone input format')


def _listen(stop, report, *, sensitivity='balanced', playback_probe=None,
            personal_sigh=None, microphone='', diagnostics=False):
    """Run on a worker; the PortAudio callback only moves bounded PCM chunks."""
    try:
        import sounddevice
        detector = LiveSighDetector()
    except (ImportError, OSError, RuntimeError, ValueError):
        report('error', '音频感知无法加载本地模型。请检查程序安装。')
        return

    if diagnostics and not detector.surround:
        detector.model.close()
        report('error', '未找到 Surround Sound 模型。')
        return

    def report_window(*values):
        report('window', values)

    nvv = None if diagnostics else NVVDetector(yamnet=None if detector.surround else detector.model)
    from .playback_meter import PlaybackMeter
    meter=PlaybackMeter()
    probe=playback_probe or meter.peak
    chunks = Queue(maxsize=5)  # 0.5 s at the 0.1 s callback block size.
    interrupted = Event()

    def captured(data, _frames, _clock_info, status):
        if stop.is_set():
            raise sounddevice.CallbackAbort
        if status:
            interrupted.set()
            return
        try:
            chunks.put_nowait((time.monotonic(), bytes(data)))
        except Full:
            interrupted.set()

    try:
        if stop.is_set():
            return
        index = microphone_index(sounddevice, microphone)
        rate, channels = _input_format(sounddevice, index)
        window_frames = round(rate * detector.model.window_seconds)
        hop_frames = round(rate * detector.model.hop_seconds)
        samples = np.empty(0, dtype=np.float32)
        last_probe=-math.inf;last_playback=-math.inf;playback_state=None
        personal_raw = np.empty(0, dtype=np.float32)
        personal_window_frames = round(rate * 2.0)
        last_personal = -math.inf
        meter.start()
        try:
            with sounddevice.RawInputStream(device=index, samplerate=rate, channels=channels, dtype='float32',
                                            blocksize=round(rate * 0.1), callback=captured):
                report('listening', (sounddevice.query_devices(index, kind='input')['name'], rate)
                       if diagnostics else None)
                last_audio = time.monotonic()
                while not stop.is_set():
                    if interrupted.is_set():
                        interrupted.clear()
                        samples = np.empty(0, dtype=np.float32)
                        personal_raw = np.empty(0, dtype=np.float32)
                        detector.gate.interrupt()
                        # Drop contaminated continuity and let fresh chunks start a new window.
                        for _ in range(chunks.maxsize):
                            try:
                                chunks.get_nowait()
                            except Empty:
                                break
                    try:
                        timestamp, data = chunks.get(timeout=0.15)
                    except Empty:
                        if time.monotonic() - last_audio > 4:
                            report('error', '麦克风暂未提供音频。请检查设备后重新开启音频感知。')
                            return
                        continue
                    last_audio = timestamp
                    if stop.is_set():
                        break
                    block = np.frombuffer(data, dtype=np.float32).reshape(-1, channels)
                    mono = block[:, 0] if channels == 1 else block.mean(axis=1)
                    if diagnostics:
                        report('level', float(np.sqrt(np.mean(mono ** 2))))
                    samples = np.concatenate((samples, mono))
                    if (not detector.surround and personal_sigh is not None
                            and personal_sigh.templates):
                        personal_raw = np.concatenate((personal_raw, mono))[-personal_window_frames:]
                    if samples.size < window_frames:
                        continue
                    window = samples[:window_frames]
                    samples = samples[hop_frames:]
                    now=time.monotonic()
                    if now-last_probe>=0.25:
                        last_probe=now
                        try:peak=probe()
                        except (OSError,RuntimeError,ValueError):peak=None
                        if peak is not None and peak>=0.08:last_playback=now
                    playback_active=now-last_playback<=1.
                    if playback_active!=playback_state:
                        playback_state=playback_active;report('playback',playback_active)
                    candidate = detector.detect(
                        window, rate, timestamp, sensitivity, playback_active,
                        personal_sigh=personal_sigh,
                        on_window=report_window if diagnostics else None,
                    )
                    if candidate is not None:
                        last_personal=now
                    if (candidate is None and not detector.surround
                            and personal_sigh is not None and personal_sigh.templates
                            and len(personal_raw) == personal_window_frames
                            and not playback_active and now-last_personal >= 15):
                        from .personal_sigh import SAMPLE_RATE
                        personal_16k = resample_audio(personal_raw, rate, SAMPLE_RATE)
                        personal_score = personal_sigh.best_similarity(personal_16k)
                        if (personal_score is not None
                                and personal_score >= personal_sigh.threshold_for(sensitivity)):
                            last_personal=now
                            candidate=SighCandidate(now, personal_score, True, False, source='personal')
                    other = nvv.detect(window, rate, timestamp, playback_active) if nvv else None
                    if other and (other.kind != 'sigh' or timestamp - last_personal >= 15):
                        candidate = other
                        if other.kind == 'sigh':
                            last_personal = timestamp
                            detector.last_event = timestamp
                    if candidate and not stop.is_set() and not interrupted.is_set():
                        if isinstance(candidate, SighCandidate) and not diagnostics:
                            candidate = AudioCueEvent('sigh', candidate.timestamp, candidate.score,
                                candidate.acoustic_ok, candidate.playback_active, candidate.source)
                        report('candidate', candidate)
        except (sounddevice.PortAudioError, OSError, RuntimeError, ValueError):
            report('error', '本地音频感知已停止。请检查麦克风权限和设备后重试。')
    except ValueError as error:
        report('error', str(error) or '找不到可用麦克风。请检查设备和 Windows 麦克风权限。')
    except (sounddevice.PortAudioError, OSError, RuntimeError):
        report('error', '找不到可用麦克风。请检查设备和 Windows 麦克风权限。')
    finally:
        meter.close()
        if nvv: nvv.close()
        detector.model.close()


class AudioSensing(QObject):
    """Coordinate an opt-in listening session from the GUI thread."""
    candidate = Signal(object)
    status_changed = Signal(str)
    _worker_message = Signal(int, str, object)
    MAX_CANDIDATE_AGE_SECONDS = 2.0

    def __init__(self, parent=None, *, listener=None, playback_probe=None,
                 sensitivity='balanced', personal_sigh=None, microphone=''):
        super().__init__(parent)
        self.status = '音频感知已关闭'
        self.sensitivity=sensitivity if sensitivity in {'conservative','balanced','sensitive'} else 'balanced'
        self.playback_probe=playback_probe
        self.personal_sigh=personal_sigh
        self.microphone = microphone
        self._listener = listener or (lambda stop,report:_listen(stop,report,
            sensitivity=self.sensitivity,playback_probe=self.playback_probe,
            personal_sigh=self.personal_sigh, microphone=self.microphone))
        self._wanted = False
        self._closed = False
        self._failed = False
        self._serial = 0
        self._thread = None
        self._stop = None
        self._playback_active=False
        self._worker_message.connect(self._handle_message, Qt.ConnectionType.QueuedConnection)

    def update(self, *, enabled, studying, inhibited=False):
        """Call after consent, activity, playback or dictation state changes."""
        if self._closed:
            return
        wanted = bool(enabled and studying and not inhibited)
        if wanted != self._wanted:
            self._failed = False
        self._wanted = wanted
        if not self._wanted:
            if self._stop is not None:
                self._stop.set()
            if not enabled:
                self._set_status('音频感知已关闭')
            elif inhibited:
                self._set_status('语音输入或播报期间暂停感知')
            else:
                self._set_status('开始学习后启用本地音频感知')
        elif self._thread is None and not self._failed:
            self._start()

    def _set_status(self, value):
        if self.status != value:
            self.status = value
            self.status_changed.emit(value)

    def set_sensitivity(self,value):
        if value not in {'conservative','balanced','sensitive'} or value==self.sensitivity:return
        self.sensitivity=value
        if self._stop is not None:self._stop.set()

    def set_microphone(self, name):
        self.microphone = name
        self._failed = False
        if self._stop is not None:
            self._stop.set()

    def _start(self):
        self._serial += 1
        serial = self._serial
        stop = self._stop = Event()
        self._set_status('正在启动本地音频感知…')

        def report(kind, data=None):
            if not stop.is_set() or kind == 'finished':
                try:
                    self._worker_message.emit(serial, kind, data)
                except RuntimeError:
                    pass  # The GUI was destroyed during application shutdown.

        def run():
            try:
                self._listener(stop, report)
            except Exception:
                report('error', '音频感知遇到问题。请重新开启该功能。')
            finally:
                report('finished')

        self._thread = Thread(target=run, name='momo-audio-sensing', daemon=True)
        self._thread.start()

    @Slot(int, str, object)
    def _handle_message(self, serial, kind, data):
        if self._closed or serial != self._serial or self._stop is None:
            return
        if kind == 'finished':
            stopped = self._stop.is_set()
            self._stop = self._thread = None
            if self._wanted and not self._failed:
                if stopped:
                    self._start()
                else:
                    self._failed = True
                    self._set_status('音频感知已停止。请重新开启该功能。')
            return
        if self._stop.is_set() or not self._wanted:
            return
        if kind == 'listening':
            self._set_status(self._listening_status())
        elif kind=='playback':
            self._playback_active=bool(data);self._set_status(self._listening_status())
        elif kind == 'error':
            self._failed = True
            self._set_status(data)
        elif kind == 'candidate' and 0 <= time.monotonic() - data.timestamp <= self.MAX_CANDIDATE_AGE_SECONDS:
            self._set_status(self._listening_status()+' · 收到声音线索')
            self.candidate.emit(data)

    def _listening_status(self):
        label={'conservative':'保守','balanced':'均衡','sensitive':'灵敏'}[self.sensitivity]
        personal = (f' · 个人样本 {len(self.personal_sigh.templates)} 段'
                    if self.personal_sigh is not None and self.personal_sigh.templates else '')
        model_name = 'Surround Sound' if SURROUND_MODEL_PATH.is_file() else 'YAMNet'
        return ('本地音频感知中 · '+model_name+' · 灵敏度：'+label+personal
                +(' · 检测到电脑外放，已提高门槛' if self._playback_active else ''))

    def wait_for_release(self, timeout=1.5):
        """Wait for an inhibited/stopped worker thread to close its audio stream."""
        thread = self._thread
        if thread is not None and thread.is_alive():
            if self._stop is not None:
                self._stop.set()
            thread.join(timeout=timeout)

    def shutdown(self):
        self._closed = True
        self._wanted = False
        stop = self._stop
        thread = self._thread
        self._stop = None
        self._thread = None
        if stop is not None:
            stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1)
