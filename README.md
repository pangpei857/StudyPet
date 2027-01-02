# StudyPet · 猫咪学习搭子

Momo 是一只住在 Windows 桌面上的学习搭子。点小猫脚下的「开始专注」，写下这轮要做的事。休息时，它会慢慢蜷起来睡觉。想记件小事，也可以点「聊天」，直接说「30 分钟后提醒我喝水」。专注计时、待办和基础聊天开箱即可使用。

<img src="assets/cat-animations/portrait.png" width="220" alt="Momo 全身待机形象">

## 下载与启动

v2.0 公测版请使用实验室提供的便携 ZIP，详见[公测上手与隐私说明](docs/公测上手与隐私说明.md)。下表链接保留给使用 v1.1.0 的 Windows 64 位用户。

| 下载 v1.1.0 | 启动方式 |
| --- | --- |
| [Windows 安装包](https://github.com/pangpei857/StudyPet/releases/download/v1.1.0/MomoStudyPet-Setup.exe) | 双击运行中文安装向导，可选择安装位置、桌面快捷方式和开机自启。 |
| [绿色便携版](https://github.com/pangpei857/StudyPet/releases/download/v1.1.0/MomoStudyPet-Portable-win64.zip) | 完整解压 ZIP，打开 `Momo` 文件夹，双击 `Momo.exe`。移动时请一起移动同目录的 `_internal`。 |

找不到小猫时，单击 Windows 系统托盘中的猫咪图标即可找回。要彻底退出，请使用托盘菜单。[所有发布版本](https://github.com/pangpei857/StudyPet/releases)

## 和 Momo 学一轮

1. **定个小目标。** 点猫脚下的「开始专注」，输入任务和时长。计时中可以暂停、继续，或先休息一会儿。「回顾」里可以查看每轮用时和学习小结。
2. **随手记下一件事。** 点「待办」速记任务。需要定时提醒时，在聊天里输入「每天早上8点提醒我背单词」。也可以直接说「开始专注20分钟 刷线性代数题」。
3. **调整陪伴方式。** 拖动小猫可以移动位置，滚轮可以缩放。想安静学习时，可以在陪伴设置里选择「安静陪伴」或开启勿扰。

### 在桌面上逗 Momo

点猫咪脚下的「逗猫」，鼠标就变成逗猫棒。慢慢拖动羽毛，Momo 会跟着小跑。快速拉远，它会压低身子蹬地冲刺，转弯前会先减速。单击左键抖动羽毛，它会低头拍、伸爪够或跳起来扑。抓到时会冒出小爱心。

玩耍时，这块屏幕工作区里的点击只用来逗猫，避免误点底下的应用。再点一下原位置的「收起」、按 Esc 或点右键，鼠标就恢复正常，Momo 回到原位。切换到其他应用、计时结束或日程提醒到达时也会自动收起。专注和休息计时照常继续。

### 想要提示，或想自己继续

在源码版中，把任务写成「精读一篇论文」，打开完整聊天，点「给我一个提示」。Momo 会先在本机给出一步建议。可以直接试、换个方法，或点「先听我说」。卡片不自动发送消息。在聊天中单独说「我先自己想想」也可以暂停追问。

开启桌面感知后，Momo 会区分持续输入、对照资料和短暂停顿。等到空隙还会重新检查原来的线索。比如，停笔前已经放下手机，就撤回等待中的提醒。跨轮适应需要自行开启「陪伴设置 → 在本机记住我的陪伴反馈」。

[怎样体验和复核新版](docs/主动介入与学习支持验证.md) · [文献、设计取舍与评估边界](docs/介入时机与学习支持的研究依据.md)

### 聊天与语音

默认的离线陪伴能处理常用指令、拆分当前任务并回应学习状态。想用大模型问答，可以打开完整聊天面板里的「模型配置」选择服务。

- **本机模型**　先启动装有模型的 Ollama 或 LM Studio，再点「检测本机 Ollama / 本地模型」，选择模型并保存测试。本机回环服务可留空 API Key。
- **云端模型**　选择 DeepSeek、硅基流动、智谱或自定义兼容接口，填写模型和 API Key，然后点「保存并测试连接」。使用云端服务时，本次提问及选中的摘要上下文会发送至该服务。
- **语音输入**　首次点「开始语音输入」会下载约 228 MiB 的 SenseVoice 模型。下载完成后再次点击即可录音，结束时在本机转写。文字会填入输入框，可以编辑再发送。

### 摄像头、声音检测与音乐

| 可选功能 | 使用方法 |
| --- | --- |
| 视觉陪伴 | 在专注页点「设置摄像头」。本机统一使用 YOLO26s 和 RTMPose-s，结合注视目标和手部线索判断是否持续看手机。可先用「视频测试」观察效果。[手机使用判断](docs/手机使用判断.md) · [侧置摄像头说明](docs/主动陪伴与侧置摄像头.md) |
| 声音检测 | 在陪伴设置里分别选择叹气、喷嚏与连续咳嗽、笑声。Surround Sound 和 YAMNet 在本机运行，笑声只用于上下文和减少误报。 |
| QQ 音乐 | 开启音乐联动并用 QQ 音乐播放歌曲，小猫旁的音乐条可以显示曲目信息、暂停或切歌。 |

### 多人入镜时如何切换主用户

从 v1.1.0 起，安装版和便携版均支持主用户跟踪。开启摄像头时，先让学习者单独入镜，或坐在镜头前景。预览会标出主用户和次要用户，Momo 根据主用户的手机使用、表情和姿态给出提醒。有人从镜头前经过、遮挡主用户时，Momo 会暂缓使用归属不清的信号。换人学习时，让新用户坐到镜头前，再点「重新锁定」。

## 本地数据

每轮结束会生成 Markdown 学习总结，默认保存在数据目录的 summaries 子目录。陪伴设置可更换目录。科研日志默认关闭，开启后只写入本机，需要自行导出分享。

新问答原文仅在本次运行中使用。配置、专注记录、待办、问答目录、长期记忆、语音模型及日志保存在 `%LOCALAPPDATA%\Momo\MomoStudyPet\`。可以把这个路径粘贴到资源管理器地址栏打开。安装版和便携版在同一 Windows 账户下共用这些数据，卸载时默认保留。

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

单独构建 v2.0 公测目录和便携 ZIP 时，使用 PowerShell 7 运行 `pwsh -File .\build.ps1 -BetaPortable`，输出在 `release\v2.0`。此方式无需 Inno Setup。

需要同时生成安装包和便携 ZIP 时，安装 **Inno Setup 6.5 或更高的 6.x 版本**，再运行下列命令。两个分发文件都会写入 `release\`。

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Release
```

第三方模型随附各自的来源与许可说明。[视觉模型来源](assets/models/NOTICE.md) · [模型校验清单](assets/models/manifest.json) · [Surround Sound 说明](assets/models/SURROUND-SOUND-NOTICE.md) · [YAMNet 说明](assets/models/YAMNET-NOTICE.md)
