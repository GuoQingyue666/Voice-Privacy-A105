# 声纹实验室 · A105

用同一段 0.2 秒扰动处理不同录音，比较声纹识别与语音内容的变化。项目按 Karimov 等人的论文独立实现核心方法，训练与评估规模见[实验报告](REPORT.md)。网页支持原声与处理后音频切换、窄带模拟和八人注册库对照。

![公开示例与实验结果](demo-v2.jpg)

## 下载权重

[从百度网盘下载 A105-weights-v2.zip](https://pan.baidu.com/s/1_0xQPEiXDLW3zlAb6Idx0w?pwd=4qyy)　提取码 `4qyy`

压缩包 SHA-256 为 `c4ce0640d1a67c5837fd9c2f54530a9619a632ea3a86dbeafa0fefbdfd75d2d2`。

将权重包解压到包含 server.py 的目录，合并同名文件夹。检查 cache/ecapa/embedding_model.ckpt、demo/gallery.npz 和 runs/selected/patch.pt 位于该目录下。包中包含 SpeechBrain 预训练模型和许可证、三组训练权重以及公开语音注册特征。详见[来源说明](THIRD_PARTY.md)。

## Windows 快速演示

安装 64 位 Python 3.13，在项目根目录打开 PowerShell。首次安装需要联网。演示仅使用 CPU，无需下载训练集或 Whisper。

```powershell
python verify_weights.py
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-server.txt
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000 ，点击“生成并对比”。保留公开示例，依次尝试默认原始、默认窄带、增强窄带。已有环境实测原声均识别为 1988，处理后依次为 1462、1988、2803。其他录音没有注册身份，只展示声纹变化。停止服务按 Ctrl+C。

另开终端运行 `.\.venv\Scripts\python.exe tests/test_service.py` 验证处理、异常输入和下载。云端部署见[部署说明](DEPLOY.md)。如需 GPU 训练，请在独立的源码副本中先解压权重，再运行 setup.ps1 安装完整 CUDA 环境。

## 华为云实测

Ubuntu 22.04 上通过 systemd 运行 CPU 服务。公开示例在默认原始、默认窄带、增强窄带下依次预测为 1462、1988、2803。详见[部署记录与日志](REPORT.md#51-华为云实测)和[复现步骤](DEPLOY.md)。

## 补充验证

在原有 8 位说话人的 120 段新录音上，窄带条件下默认方案误识别 22 段，增强方案误识别 84 段。下表对应原测 40 段。两批录音分开统计。

## 实测结果

LibriSpeech dev-clean重新划分，24位训练、8位验证、8位测试说话人。测试40段，原声40段全部识别正确。仅在验证集选训练轮次。

| 方法 | 识别失败率 | Whisper英文词错误率 | STOI |
|---|---:|---:|---:|
| 原声 | 0% | 5.1% | 1.000 |
| Exponential TV（默认） | 52.5%（21/40） | 19.3% | 0.894 |
| L2对照 | 47.5%（19/40） | 26.5% | 0.890 |
| 近似匹配RMS随机噪声 | 0%（0/40） | 未测 | 未测 |
| 重采样增强（探索） | 62.5%（25/40） | 31.1% | 0.886 |

默认方案平均SNR 17.94dB。8kHz往返重采样使默认方案识别失败率降至12.5%；增强方案在该条件下为62.5%，但内容损失更大。默认演示保留原方案。这里的失败率只计算原本识别正确的样本，不等同于真实世界匿名保证。单一种子、小样本结果不能声称统计显著。

## 文件导航

- `REPORT.md`：方法、实验、结果、局限与引用。
- `pipeline.py` / `core.py`：预处理、模型加载、训练与核心损失。
- `experiments.py` / `evaluate_improvement.py` / `quality.py`：验证选模、主实验、探索改进、STOI和WER。
- `runs/*.json`：完整逐样本结果；各训练目录含5轮权重和训练历史。
- `server.py` / `web/index.html`：本地网页与接口；`DEPLOY.md` / `Dockerfile`：云端交付材料。
- `THIRD_PARTY.md`：数据、模型和论文来源；`fetch_assets.py`：校验和下载数据与可选Whisper权重。

## 从头复现实验

下列步骤会覆盖相应实验结果，请先备份现有runs。从源码复现时需下载原始数据。命令均在项目目录执行。

```powershell
.\run.ps1 fetch_assets.py --data --whisper
.\run.ps1 prepare_data.py
.\run.ps1 pipeline.py check --manifest manifest-test.csv
.\run.ps1 pipeline.py train --manifest manifest-validation.csv --seconds 20 --epochs 5 --loss exp_tv --output runs/exp-tv
.\run.ps1 pipeline.py train --manifest manifest-validation.csv --seconds 20 --epochs 5 --loss l2 --output runs/l2
.\run.ps1 experiments.py
.\run.ps1 pipeline.py train --manifest manifest-validation.csv --seconds 20 --epochs 5 --loss exp_tv --augment resample --output runs/resample-aug
.\run.ps1 evaluate_improvement.py
.\run.ps1 build_gallery.py
.\run.ps1 extension.py
.\run.ps1 quality.py
.\run.ps1 -m unittest discover -s tests -p test_core.py -v
```

所有训练使用seed=42、batch=1。RTX4060 8GB实测5轮约84–92秒，PyTorch峰值分配显存约805–807MB（不等于整机总显存占用）。环境：Python3.13.5、PyTorch2.7.1+cu126、SpeechBrain1.0.3，完整版本见requirements-windows.lock.txt。GPU运行可能存在跨平台微小数值差异。

