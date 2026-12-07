# StudyPet · 猫咪学习搭子

Momo 是一只住在 Windows 桌面上的学习搭子。点小猫脚下的「开始专注」，写下这轮要做的事。休息时，它会慢慢蜷起来睡觉。想记件小事，也可以点「聊天」，直接说「30 分钟后提醒我喝水」。专注计时、待办和基础聊天开箱即可使用。

<img src="assets/cat-animations/portrait.png" width="220" alt="Momo 全身待机形象">

## 下载与启动

Windows 64 位用户任选一种方式即可。两种版本都已包含 Python、桌面界面和本地视觉、叹气检测模型。

| 下载 v1.0.0 | 启动方式 |
| --- | --- |
| [Windows 安装包 · 364 MiB](https://github.com/pangpei857/StudyPet/releases/download/v1.0.0/MomoStudyPet-Setup.exe) | 双击运行中文安装向导，可选择安装位置、桌面快捷方式和开机自启。 |
| [绿色便携版 · 392 MiB](https://github.com/pangpei857/StudyPet/releases/download/v1.0.0/MomoStudyPet-Portable-win64.zip) | 完整解压 ZIP，打开 `Momo` 文件夹，双击 `Momo.exe`。移动时请一起移动同目录的 `_internal`。 |

找不到小猫时，单击 Windows 系统托盘中的猫咪图标即可找回。要彻底退出，请使用托盘菜单。[所有发布版本](https://github.com/pangpei857/StudyPet/releases)

## 和 Momo 学一轮

1. **定个小目标。** 点猫脚下的「开始专注」，输入任务和时长。计时中可以暂停、继续，或先休息一会儿。「回顾」里可以查看每轮用时和学习小结。
2. **随手记下一件事。** 点「待办」速记任务。需要定时提醒时，在聊天里输入「每天早上8点提醒我背单词」。也可以直接说「开始专注20分钟 刷线性代数题」。
3. **调整陪伴方式。** 拖动小猫可以移动位置，滚轮可以缩放。想安静学习时，可以在陪伴设置里选择「安静陪伴」或开启勿扰。

### 聊天与语音

默认的离线陪伴能处理常用指令、拆分当前任务并回应学习状态。想用大模型问答，可以打开完整聊天面板里的「模型配置」选择服务。

- **本机模型**　先启动装有模型的 Ollama 或 LM Studio，再点「检测本机 Ollama / 本地模型」，选择模型并保存测试。本机回环服务可留空 API Key。
- **云端模型**　选择 DeepSeek、硅基流动、智谱或自定义兼容接口，填写模型和 API Key，然后点「保存并测试连接」。使用云端服务时，对话及所选上下文会发送至该服务。
- **语音输入**　首次点「开始语音输入」会下载约 228 MiB 的 SenseVoice 模型。下载完成后再次点击即可录音，结束时在本机转写。文字会填入输入框，可以编辑再发送。

### 摄像头、叹气检测与音乐

| 可选功能 | 使用方法 |
| --- | --- |
| 视觉陪伴 | 在专注页点「设置摄像头」，选择设备、开启预览，再按面板提示校准姿态。默认使用 YOLO26s + RTMPose-s，可切换侧置摄像头或轻量方案。[侧置摄像头说明](docs/主动陪伴与侧置摄像头.md) |
| 叹气检测 | 在陪伴设置里开启麦克风检测。Surround Sound 在本机分析声音，可调整灵敏度，也可录入个人叹气样本。 |
| QQ 音乐 | 开启音乐联动并用 QQ 音乐播放歌曲，小猫旁的音乐条可以显示曲目信息、暂停或切歌。 |

### 多人入镜时如何切换主用户

当前 `main` 分支支持主用户跟踪，可按下方「从源码运行」体验。开启摄像头时，先让学习者单独入镜，或坐在镜头前景。预览会标出主用户和次要用户，Momo 根据主用户的手机使用、表情和姿态给出提醒。有人从镜头前经过、遮挡主用户时，Momo 会暂缓使用归属不清的信号。换人学习时，让新用户坐到镜头前，再点「重新锁定」。

## 本地数据

配置、专注记录、待办、聊天、长期记忆、语音模型及日志保存在 `%LOCALAPPDATA%\Momo\MomoStudyPet\`。可以把这个路径粘贴到资源管理器地址栏打开。安装版和便携版在同一 Windows 账户下共用这些数据，卸载时默认保留。

摄像头画面和麦克风声音在本机处理。云端 API Key 由 Windows DPAPI 加密保存，换电脑后需要重新填写。排查运行问题可先查看数据目录中的 `momo.log`。

## 从源码运行

在 Windows 上安装 **64 位 Python 3.12**。在 PowerShell 中克隆仓库、创建虚拟环境并启动程序。

```powershell
git clone https://github.com/pangpei857/StudyPet.git
cd StudyPet
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe main.py
```

环境准备好后也可以双击 `启动桌宠.cmd`。仓库包含渲染好的猫咪动画和应用使用的本地视觉模型。

### 测试与打包

以下两条命令分别运行单元测试和桌面冒烟测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe main.py --smoke-test
```

运行以下命令会生成 PyInstaller 目录版，入口是 `dist-current\Momo\Momo.exe`。

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

需要同时生成安装包和便携 ZIP 时，安装 **Inno Setup 6.5 或更高的 6.x 版本**，再运行下列命令。两个分发文件都会写入 `release\`。

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Release
```

第三方模型随附各自的来源与许可说明。[视觉模型来源](assets/models/NOTICE.md) · [模型校验清单](assets/models/manifest.json) · [Surround Sound 说明](assets/models/SURROUND-SOUND-NOTICE.md)
