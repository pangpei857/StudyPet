# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from importlib.util import find_spec
from sysconfig import get_path

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, copy_metadata

if find_spec('sherpa_onnx') is None:
    raise RuntimeError('Missing sherpa-onnx. Install requirements-dev.txt before packaging.')
site = Path(get_path('platlib'))
mp_data, mp_bins, mp_hidden = collect_all('mediapipe', include_py_files=False,
                                          filter_submodules=lambda n: 'test' not in n.split('.'))
cam_data, cam_bins, cam_hidden = collect_all('cv2_enumerate_cameras')
sherpa_data, sherpa_bins, sherpa_hidden = collect_all('sherpa_onnx', include_py_files=False)
camera_libs = site / 'cv2_enumerate_cameras.libs'
cam_bins += [(str(path), camera_libs.name) for path in camera_libs.glob('*.dll')]

winrt_modules = ['winrt.runtime', 'winrt._winrt', 'winrt.windows.media.control',
                 'winrt.windows.foundation', 'winrt.windows.foundation.collections',
                 'winrt.windows.storage.streams']
winrt_data = [(str(path), str(path.parent.relative_to(site)))
              for path in (site / 'winrt').rglob('_table.pywinrt')]
winrt_bins = [(str(path), str(path.parent.relative_to(site)))
              for path in (site / 'winrt').rglob('*.pyd')]
audio_dir = Path('_sounddevice_data/portaudio-binaries')
binaries = (mp_bins + cam_bins + sherpa_bins + winrt_bins + collect_dynamic_libs('onnxruntime')
            + [(str(site / audio_dir / 'libportaudio64bit.dll'), str(audio_dir))])

model_files = ['face_landmarker.task', 'hand_landmarker.task',
               'phone_yolo26s.onnx', 'rtmpose_s_body7.onnx', 'gazelle_pico_inout.onnx',
               'puc_l_48x48.onnx', 'phone_fusion.onnx', 'GAZELLE-LICENSE.txt', 'PUC-LICENSE.txt',
               'manifest.json', 'NOTICE.md', 'ULTRALYTICS-LICENSE.txt', 'MMPOSE-LICENSE.txt',
               'surround-sigh.onnx', 'SURROUND-SOUND-NOTICE.md',
               'yamnet.tflite', 'YAMNET-LICENSE.txt', 'YAMNET-NOTICE.md']
if Path('assets/models/nvv-multiclass.onnx').is_file():
    model_files.append('nvv-multiclass.onnx')
datas = [('assets/cat-animations', 'assets/cat-animations'), ('assets/cat.ico', 'assets')]
datas += [(str(Path('assets/models') / name), 'assets/models') for name in model_files]
datas += mp_data + cam_data + winrt_data + copy_metadata('onnxruntime')
datas += [(src, dest) for src, dest in sherpa_data if Path(src).suffix not in {'.h', '.lib'}]
a = Analysis(
    ['main.py'], pathex=[], binaries=binaries, datas=datas,
    hiddenimports=mp_hidden + cam_hidden + sherpa_hidden + winrt_modules,
    hookspath=[], hooksconfig={}, runtime_hooks=[],
    excludes=['torch','torchvision','ultralytics','IPython','pytest','tkinter','tests','mediapipe.tasks.python.test'],
    noarchive=False, optimize=0,
)

def ship(entry):
    path = Path(entry[0])
    name = path.name.lower()
    if name in {'icuuc.dll', 'icudt78.dll'} or name == 'onnxruntime.dll' and len(path.parts) == 1:
        return False
    if name.startswith('libportaudio') and name != 'libportaudio64bit.dll':
        return False
    return not {'test', 'tests', '__pycache__'}.intersection(path.parts)

a.binaries = [entry for entry in a.binaries if ship(entry)]
a.datas = [entry for entry in a.datas if ship(entry)]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Momo', debug=False,
          bootloader_ignore_signals=False, strip=False, upx=False, console=False,
          disable_windowed_traceback=False, icon='assets/cat.ico')
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='Momo')
