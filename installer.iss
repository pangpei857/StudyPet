[Setup]
AppId=MomoStudyPet
AppName=猫咪学习搭子
AppVersion=2.0.0
DefaultDirName={autopf}\MomoStudyPet
DefaultGroupName=猫咪学习搭子
DisableDirPage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=release
OutputBaseFilename=MomoStudyPet-Setup
SetupIconFile=assets\cat.ico
UninstallDisplayIcon={app}\Momo.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
RestartApplications=no

[Languages]
Name: "zhCN"; MessagesFile: "ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"
Name: "autorun"; Description: "登录 Windows 时自动启动"; Flags: unchecked

[Files]
Source: "dist-current\Momo\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; Only retire the old bundled camera assets when upgrading in place.
Type: files; Name: "{app}\_internal\assets\models\phone_yolov8s.onnx"
Type: files; Name: "{app}\_internal\assets\models\phone_yolo11s.onnx"
Type: files; Name: "{app}\_internal\assets\models\pose_landmarker_lite.task"
Type: files; Name: "{app}\_internal\assets\models\semiuhpe_resnet50.onnx"
Type: files; Name: "{app}\_internal\assets\models\SEMIUHPE-LICENSE.txt"

[Icons]
Name: "{group}\猫咪学习搭子"; Filename: "{app}\Momo.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\猫咪学习搭子"; Filename: "{app}\Momo.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "MomoStudyPet"; ValueData: """{app}\Momo.exe"""; Flags: uninsdeletevalue; Tasks: autorun
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "MomoStudyPet"; Flags: deletevalue; Tasks: not autorun

[Run]
Filename: "{app}\Momo.exe"; Description: "启动猫咪学习搭子"; Flags: postinstall nowait skipifsilent

[Code]
// Talk to the same per-profile QLocalServer as Momo.exe --quit. This also
// reaches a portable instance before the first installation has any files.
function OpenPipe(Name: String; Access, Sharing, Security, Creation, Flags, Template: LongWord): THandle;
  external 'CreateFileW@kernel32.dll stdcall';
function ServerPid(Pipe: THandle; var Pid: LongWord): Boolean;
  external 'GetNamedPipeServerProcessId@kernel32.dll stdcall';
function WriteCommand(Pipe: THandle; var Data: LongWord; Size: LongWord; var Written: LongWord; Overlap: LongWord): Boolean;
  external 'WriteFile@kernel32.dll stdcall';
function OpenProcess(Access: LongWord; Inherit: Boolean; Pid: LongWord): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(Handle: THandle; Timeout: LongWord): LongWord;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function CloseCompanion(): Boolean;
var
  Name: String;
  Pipe, Process: THandle;
  Pid, Data, Written, Error: LongWord;
begin
  Name := ExpandConstant('{localappdata}\Momo\MomoStudyPet');
  StringChangeEx(Name, '\', '-', True);
  StringChangeEx(Name, ':', '', True);
  Pipe := OpenPipe('\\.\pipe\MomoStudyPet-' + Name, $C0000000, 0, 0, 3, 0, 0);
  if Pipe = THandle(-1) then begin
    Error := DLLGetLastError;
    Result := Error = 2;
    exit;
  end;
  Result := False;
  try
    if not ServerPid(Pipe, Pid) then exit;
    Process := OpenProcess($100000, False, Pid);
    if Process = 0 then exit;
    try
      Data := $74697571; // ASCII quit, little endian
      Result := WriteCommand(Pipe, Data, 4, Written, 0) and (Written = 4);
      if Result then Result := WaitForSingleObject(Process, 20000) = 0;
    finally
      CloseHandle(Process);
    end;
  finally
    CloseHandle(Pipe);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  if not CloseCompanion() then Result := '请先从托盘退出猫咪学习搭子，然后重试。';
end;

function InitializeUninstall(): Boolean;
begin
  Result := CloseCompanion();
  if not Result then SuppressibleMsgBox('请先从托盘退出猫咪学习搭子，然后重新卸载。', mbError, MB_OK, IDOK);
end;

