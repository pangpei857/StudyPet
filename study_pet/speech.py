"""Windows-local dictation and read-aloud without recording files or cloud calls."""

import base64
import binascii
import ctypes
from ctypes import wintypes
import importlib.util
import logging
import os
from pathlib import Path
import sys
import threading

from PySide6.QtCore import QObject, QProcess, Qt, QTimer, Signal

from .sensevoice_asr import (
    MAX_RECORD_SECONDS,
    SenseVoiceEngine,
    download_sensevoice_model,
    open_input_stream,
    prepare_audio_for_asr,
)


# The .NET event handlers run independently of PowerShell's input loop.
_DICTATION = r"""
using System;
using System.Linq;
using System.Speech.Recognition;
using System.Text;
using System.Threading;

public static class MomoDictation {
    public static void Run() {
        var recognizers = SpeechRecognitionEngine.InstalledRecognizers();
        var recognizer = recognizers.FirstOrDefault(r => r.Culture.Name == "zh-CN")
            ?? recognizers.FirstOrDefault(r => r.Culture.TwoLetterISOLanguageName == "zh");
        if (recognizer == null) {
            Console.WriteLine("ERROR NO_CHINESE_RECOGNIZER");
            return;
        }
        using (var engine = new SpeechRecognitionEngine(recognizer))
        using (var completed = new ManualResetEvent(false))
        using (var stop = new EventWaitHandle(false, EventResetMode.ManualReset,
               @"Local\MomoDictationStop-" + System.Diagnostics.Process.GetCurrentProcess().Id)) {
            try {
                engine.LoadGrammar(new DictationGrammar());
            } catch (Exception) {
                Console.WriteLine("ERROR DICTATION_UNAVAILABLE");
                return;
            }
            try {
                engine.SetInputToDefaultAudioDevice();
            } catch (Exception) {
                Console.WriteLine("ERROR MICROPHONE_UNAVAILABLE");
                return;
            }
            var words = new StringBuilder();
            Exception failure = null;
            int peak = 0;
            engine.AudioLevelUpdated += (sender, e) => { peak = Math.Max(peak, e.AudioLevel); };
            engine.SpeechRecognized += (sender, e) => {
                if (words.Length < 6000 && !String.IsNullOrWhiteSpace(e.Result.Text)) {
                    var text = e.Result.Text.Trim();
                    words.Append(text);
                    Console.WriteLine("PART " + Convert.ToBase64String(Encoding.UTF8.GetBytes(text)));
                    Console.Out.Flush();
                }
            };
            engine.RecognizeCompleted += (sender, e) => {
                failure = e.Error;
                completed.Set();
            };
            engine.RecognizeAsync(RecognizeMode.Multiple);
            Console.WriteLine("READY");
            Console.Out.Flush();
            if (WaitHandle.WaitAny(new WaitHandle[] { completed, stop }) == 1) {
                engine.RecognizeAsyncStop();
                completed.WaitOne();
            }
            if (failure != null) {
                Console.WriteLine("ERROR MICROPHONE_UNAVAILABLE");
                Console.Out.Flush();
                return;
            }
            if (words.Length == 0) {
                Console.WriteLine(peak == 0 ? "ERROR NO_INPUT_LEVEL" : "ERROR NO_SPEECH");
                Console.Out.Flush();
                return;
            }
            Console.WriteLine("TEXT " + Convert.ToBase64String(Encoding.UTF8.GetBytes(words.ToString())));
            Console.Out.Flush();
        }
    }
}
"""

_RECOGNIZE_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try {
    Add-Type -AssemblyName System.Speech
    $definition = @'
""" + _DICTATION + r"""
'@
    $speech = [System.Speech.Recognition.SpeechRecognitionEngine].Assembly.Location
    Add-Type -TypeDefinition $definition -ReferencedAssemblies @('System.dll', 'System.Core.dll', $speech)
    [MomoDictation]::Run()
} catch {
    [Console]::WriteLine('ERROR DICTATION_UNAVAILABLE')
}
"""

_SPEAK_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$synthesizer = $null
try {
    Add-Type -AssemblyName System.Speech
    $encoded = [Console]::ReadLine()
    if (-not $encoded) { return }
    $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded))
    $synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer
    if ($text -match '\p{IsCJKUnifiedIdeographs}') {
        $voice = $synthesizer.GetInstalledVoices() | Where-Object {
            $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'zh'
        } | Select-Object -First 1
        if ($null -eq $voice) {
            [Console]::WriteLine('ERROR NO_CHINESE_VOICE')
            return
        }
        $synthesizer.SelectVoice($voice.VoiceInfo.Name)
    }
    $synthesizer.SetOutputToDefaultAudioDevice()
    $synthesizer.Speak($text)
    [Console]::WriteLine('DONE')
} catch {
    [Console]::WriteLine('ERROR PLAYBACK_UNAVAILABLE')
} finally {
    if ($null -ne $synthesizer) { $synthesizer.Dispose() }
}
"""

_MESSAGES = {
    "NO_CHINESE_RECOGNIZER": "未找到 Windows 中文听写引擎。请在系统中安装可用于桌面应用的中文语音识别组件，或使用文字输入。",
    "DICTATION_UNAVAILABLE": "本地语音识别无法启动，请检查麦克风或重试。",
    "MICROPHONE_UNAVAILABLE": "无法读取麦克风。请检查 Windows 默认输入设备、麦克风权限和设备占用状态。",
    "DICTATION_TIMEOUT": "本地听写未能及时结束，请重试。",
    "NO_SPEECH": "这次没有识别到清晰语音，请靠近麦克风再试一次。",
    "NO_INPUT_LEVEL": "没有检测到麦克风输入电平。请在 Windows 设置 → 系统 → 声音 → 输入，检查默认麦克风、静音和输入音量。",
    "NO_CHINESE_VOICE": "未找到可用的 Windows 中文播报语音。请在系统中安装中文朗读语音。",
    "PLAYBACK_UNAVAILABLE": "Windows 语音播报失败。请检查系统的朗读语音和输出设备。",
}


def _sensevoice_deps_available():
    return (
        importlib.util.find_spec("sherpa_onnx") is not None
        and importlib.util.find_spec("sounddevice") is not None
    )


class LocalSpeech(QObject):
    """One local speech operation at a time: SenseVoice-Small offline ASR + Windows TTS."""

    state_changed = Signal(str)
    recognized = Signal(str)
    failed = Signal(str)
    download_progress = Signal(int, str)
    model_ready = Signal()

    _asr_ready = Signal(int)
    _asr_done = Signal(int, str, str)
    _dl_progress = Signal(int, int, str)
    _dl_done = Signal(int, bool, str)

    def __init__(self, parent=None, *, model_dir=None, device_provider=None):
        super().__init__(parent)
        self.state = "idle"
        self.mode = None
        self._process = None
        self._engine = SenseVoiceEngine(model_dir=model_dir)
        self._device_provider = device_provider or (lambda: "")
        self._session_id = 0
        self._asr_thread = None
        self._asr_stream = None
        self._asr_rate = 16000
        self._asr_chunks = []
        self._asr_active = False
        self._asr_cancel = None
        self._dl_thread = None
        self._dl_cancel = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._timed_out)
        self._asr_ready.connect(self._on_asr_ready, Qt.ConnectionType.QueuedConnection)
        self._asr_done.connect(self._on_asr_done, Qt.ConnectionType.QueuedConnection)
        self._dl_progress.connect(self._on_dl_progress, Qt.ConnectionType.QueuedConnection)
        self._dl_done.connect(self._on_dl_done, Qt.ConnectionType.QueuedConnection)

    @property
    def busy(self):
        return self.mode is not None

    def asr_model_ready(self):
        return self._engine.ready()

    def _use_legacy_command_path(self):
        return "_command" in self.__dict__ or not _sensevoice_deps_available()

    def start_recognition(self):
        if self.busy:
            return False
        if self._use_legacy_command_path():
            return self._start("capture", "starting", 12000)
        if not self._engine.ready():
            return self.start_model_download()
        return self._start_sensevoice_capture()

    def start_model_download(self):
        if self.busy:
            return False
        self._session_id += 1
        sid = self._session_id
        self.mode = "download"
        dl_cancel = threading.Event()
        self._dl_cancel = dl_cancel
        self._set_state("downloading")
        self.download_progress.emit(0, "首次使用离线语音输入，正在准备下载 SenseVoice-Small（约 228 MB）…")

        def worker():
            try:
                download_sensevoice_model(
                    self._engine.model_dir,
                    progress_cb=lambda pct, msg: self._dl_progress.emit(sid, pct, msg),
                    cancel_event=dl_cancel,
                )
                self._dl_done.emit(sid, True, "")
            except InterruptedError:
                self._dl_done.emit(sid, False, "CANCELLED")
            except Exception as exc:
                self._dl_done.emit(sid, False, str(exc))

        self._dl_thread = threading.Thread(target=worker, name="momo-asr-download", daemon=True)
        self._dl_thread.start()
        return True

    def _start_sensevoice_capture(self):
        self._session_id += 1
        self.mode = "capture"
        cancel_evt = threading.Event()
        self._asr_cancel = cancel_evt
        self._asr_chunks = []
        self._asr_active = True
        preferred = ""
        try:
            preferred = str(self._device_provider() or "").strip()
        except Exception:
            preferred = ""
        self._set_state("starting")

        chunks = self._asr_chunks

        def callback(indata, frames, _time_info, _status):
            if self._asr_active and not cancel_evt.is_set():
                chunks.append(indata[:, 0].copy())

        try:
            # Open PortAudio InputStream on the Qt thread (non-blocking callback, ~35 ms)
            # to avoid Windows COM STA / PortAudio enumeration hangs on background threads.
            stream, rate = open_input_stream(None, callback, preferred_name=preferred)
        except Exception as exc:
            logging.exception("SenseVoice microphone capture failed: %s", exc)
            self._asr_active = False
            self._asr_cancel = None
            self.mode = None
            code = "MICROPHONE_UNAVAILABLE" if "MICROPHONE" in str(exc) else "DICTATION_UNAVAILABLE"
            self.failed.emit(_MESSAGES.get(code, code))
            self._set_state("idle")
            return False

        self._asr_stream = stream
        self._asr_rate = rate
        self._set_state("listening")
        self._timer.start(int(MAX_RECORD_SECONDS * 1000))

        # Warm up the ONNX recognizer in the background while the user is speaking.
        def warmup():
            try:
                if not cancel_evt.is_set():
                    self._engine._ensure_recognizer()
            except Exception:
                logging.exception("SenseVoice recognizer warmup failed")

        threading.Thread(target=warmup, name="momo-sensevoice-warmup", daemon=True).start()
        return True

    def _close_asr_stream(self):
        self._asr_active = False
        stream = self._asr_stream
        self._asr_stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _finish_sensevoice_capture(self):
        sid = self._session_id
        cancel_evt = self._asr_cancel
        chunks = list(self._asr_chunks)
        rate = self._asr_rate
        self._asr_chunks = []
        self._close_asr_stream()
        self._set_state("finishing")
        self._timer.start(15000)

        def transcribe_worker():
            if cancel_evt is not None and cancel_evt.is_set():
                return
            try:
                audio, peak = prepare_audio_for_asr(chunks, rate)
                if peak < 0.002:
                    self._asr_done.emit(sid, "", "NO_INPUT_LEVEL")
                    return
                text = self._engine.transcribe(audio)
                if cancel_evt is not None and cancel_evt.is_set():
                    return
                if text:
                    self._asr_done.emit(sid, text, "")
                else:
                    self._asr_done.emit(sid, "", "NO_SPEECH")
            except Exception:
                logging.exception("SenseVoice transcription failed")
                if cancel_evt is None or not cancel_evt.is_set():
                    self._asr_done.emit(sid, "", "DICTATION_UNAVAILABLE")

        self._asr_thread = threading.Thread(target=transcribe_worker, name="momo-sensevoice-asr", daemon=True)
        self._asr_thread.start()
        return True

    def _on_asr_ready(self, sid):
        if sid != self._session_id or self.mode != "capture" or self.state != "starting":
            return
        self._set_state("listening")
        self._timer.start(int(MAX_RECORD_SECONDS * 1000))

    def _on_asr_done(self, sid, text, error_code):
        if sid != self._session_id:
            return
        self._timer.stop()
        self._asr_thread = None
        self._asr_cancel = None
        self.mode = None
        if text:
            self.recognized.emit(text)
        elif error_code:
            self.failed.emit(_MESSAGES.get(error_code, error_code))
        self._set_state("idle")

    def _on_dl_progress(self, sid, pct, msg):
        if sid != self._session_id or self.mode != "download":
            return
        self.download_progress.emit(pct, msg)

    def _on_dl_done(self, sid, ok, error_msg):
        if sid != self._session_id:
            return
        self._dl_thread = None
        self._dl_cancel = None
        self.mode = None
        if ok:
            self.model_ready.emit()
        elif error_msg and error_msg != "CANCELLED":
            self.failed.emit(error_msg)
        self._set_state("idle")

    def stop_recognition(self):
        if self.mode == "download":
            self.cancel()
            return True
        if self.mode != "capture" or self.state == "finishing":
            return False
        if self.state == "starting":
            self.cancel()
            return True
        if self._asr_stream is not None:
            return self._finish_sensevoice_capture()
        self._set_state("finishing")
        self._user_stopped = True
        if sys.platform == 'win32':
            kernel = ctypes.WinDLL('kernel32')
            kernel.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
            kernel.OpenEventW.restype = wintypes.HANDLE
            kernel.SetEvent.argtypes = kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.OpenEventW(2, False, rf'Local\MomoDictationStop-{self._process.processId()}')
            if handle:
                try:
                    kernel.SetEvent(handle)
                finally:
                    kernel.CloseHandle(handle)
        self._process.closeWriteChannel()
        self._timer.start(5000)
        return True

    def speak(self, text):
        text = str(text).strip()
        if not text:
            return False
        text = text[:1500] + ("……" if len(text) > 1500 else "")
        return self._start("speech", "speaking", 120000, base64.b64encode(text.encode("utf-8")) + b"\n")

    def cancel(self):
        self._session_id += 1
        self._timer.stop()
        if self._dl_cancel is not None:
            self._dl_cancel.set()
            self._dl_cancel = None
            self._dl_thread = None
            self.mode = None
            self._set_state("idle")
        if self._asr_cancel is not None or self._asr_stream is not None:
            if self._asr_cancel is not None:
                self._asr_cancel.set()
            self._close_asr_stream()
            self._asr_chunks = []
            self._asr_cancel = None
            self._asr_thread = None
            self.mode = None
            self._set_state("idle")
        if self._process is not None:
            self._cancelled = True
            self._process.kill()

    def shutdown(self):
        dl_thread = self._dl_thread
        asr_thread = self._asr_thread
        process = self._process
        self.cancel()
        if asr_thread is not None and asr_thread.is_alive():
            asr_thread.join(0.8)
        if dl_thread is not None and dl_thread.is_alive():
            dl_thread.join(0.5)
        if process is not None:
            # A quitting application must not leave a microphone or voice worker behind.
            process.waitForFinished(500)
        self._engine.unload()

    def _set_state(self, state):
        self.state = state
        self.state_changed.emit(state)

    @staticmethod
    def _command(mode):
        root = os.environ.get("SystemRoot")
        if sys.platform != "win32" or not root:
            return None
        executable = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if not executable.is_file():
            return None
        script = _RECOGNIZE_SCRIPT if mode == "capture" else _SPEAK_SCRIPT
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        return str(executable), ["-NoLogo", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                                 "-EncodedCommand", encoded]

    def _start(self, mode, state, deadline, payload=b""):
        if self.busy:
            return False
        command = self._command(mode)
        if not command:
            self.failed.emit("本地语音需要 Windows PowerShell 和 Windows 语音组件。")
            return False
        self._process = process = QProcess(self)
        self.mode = mode
        self._output = bytearray()
        self._terminal = None
        self._cancelled = False
        self._user_stopped = False
        self._parts = []
        self._timed_out_message = ""
        process.readyReadStandardOutput.connect(lambda: self._read(process))
        process.finished.connect(lambda _code, _status: self._finished(process))
        process.errorOccurred.connect(lambda error: self._process_error(process, error))
        if payload:
            process.started.connect(lambda: self._write_payload(process, payload))
        self._set_state(state)
        self._timer.start(deadline)
        process.start(*command)
        return True

    def _write_payload(self, process, payload):
        if self._process is process and not self._cancelled:
            process.write(payload)
            process.closeWriteChannel()

    def _process_error(self, process, error):
        if self._process is process and error == QProcess.ProcessError.FailedToStart:
            self._terminal = ("ERROR", "DICTATION_UNAVAILABLE" if self.mode == "capture" else "PLAYBACK_UNAVAILABLE")
            self._finished(process)

    def _read(self, process):
        if self._process is not process:
            return
        self._output.extend(bytes(process.readAllStandardOutput()))
        while b"\n" in self._output:
            raw_line, _, remaining = self._output.partition(b"\n")
            self._output = bytearray(remaining)
            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "READY" and self.state == "starting" and not self._cancelled:
                self._set_state("listening")
                self._timer.start(45000)
            elif line == "DONE":
                self._terminal = ("DONE", "")
            elif line.startswith("PART "):
                try:
                    part = base64.b64decode(line[5:], validate=True).decode("utf-8").strip()
                except (UnicodeError, binascii.Error):
                    part = ""
                if part:
                    self._parts.append(part)
            elif line.startswith(("TEXT ", "ERROR ")):
                self._terminal = tuple(line.split(" ", 1))
                process.kill()

    def _timed_out(self):
        if self.state == "listening":
            self.stop_recognition()
        elif self._asr_thread is not None:
            self.cancel()
            self.failed.emit(_MESSAGES["DICTATION_TIMEOUT"])
        elif self._process is not None:
            self._timed_out_message = "本地语音操作超时，请重试。"
            self._process.kill()

    def _finished(self, process):
        if self._process is not process:
            return
        self._read(process)
        self._timer.stop()
        terminal, data = self._terminal or ("ERROR", "DICTATION_UNAVAILABLE" if self.mode == "capture" else "PLAYBACK_UNAVAILABLE")
        cancelled = self._cancelled
        user_stopped = self._user_stopped
        parts = self._parts
        timeout_message = self._timed_out_message
        self._process = None
        self.mode = None
        process.deleteLater()
        if not cancelled:
            if timeout_message:
                self.failed.emit(timeout_message)
            elif user_stopped and self._terminal is None:
                if parts:
                    self.recognized.emit("".join(parts))
                else:
                    self.failed.emit(_MESSAGES["NO_SPEECH"])
            elif terminal == "TEXT":
                try:
                    result = base64.b64decode(data, validate=True).decode("utf-8").strip()
                except (UnicodeError, binascii.Error):
                    result = ""
                if result:
                    self.recognized.emit(result)
                else:
                    self.failed.emit(_MESSAGES["NO_SPEECH"])
            elif terminal == "ERROR":
                self.failed.emit(_MESSAGES.get(data, "本地语音操作失败，请重试。"))
        self._set_state("idle")
