# 本地启动与华为云交付

## 本机一键启动

在项目目录打开PowerShell：

```powershell
.\run.ps1 -m uvicorn server:app --host 127.0.0.1 --port 8000
```

浏览器访问 http://127.0.0.1:8000 。默认使用CPU演示，不占用训练显卡。需要GPU时，在启动前设置 `$env:UAP_DEVICE='cuda'`。

## 华为云 ECS 实测方案

在 Ubuntu 22.04 x86_64 上以 root 登录，使用 4 核 8 GiB 实例。第一次部署用的是完整 V2 包，GitHub 源码版须先在项目根目录合并权重包。以下是便于复现的原生部署步骤。服务只监听回环地址。

```bash
apt-get update
apt-get install -y python3-venv libsndfile1 libgomp1
python3 verify_weights.py
python3 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-server.txt 'ruamel.yaml<0.19' 'numpy<2.3'
.venv/bin/python -m pip check
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

完整包若没有 verify_weights.py，使用压缩包校验值。前台复现时保持终端开启。已经部署好的 ECS 由 systemd 管理，无需重复运行上面的安装命令。在新开的 Windows 终端执行下列命令，把 YOUR_ECS_IP 换成公网 IP。

```powershell
ssh -L 127.0.0.1:18000:127.0.0.1:8000 root@YOUR_ECS_IP
```

浏览器访问 http://127.0.0.1:18000 。本次 ECS 实例可使用下列命令展示运行状态和实时日志。

```bash
systemctl is-active a105-voice-v2
journalctl -u a105-voice-v2 -f -n 5
```

独立复现实例可在项目目录执行 .venv/bin/python tests/test_service.py。Dockerfile 为备选方案，本次 Docker Hub 拉取超时，未验证容器构建。

## 接入课程前端的API

- GET /health：服务与扰动文件状态；这不是模型实际推理通过证明。
- POST /api/protect：multipart文件字段file，WAV/FLAC，10MB以内，0.4–30秒，至多双声道。
- 返回original/protected音频地址、snr_db、cosine_similarity、seconds、duration和波形包络。
- GET /api/results：实际实验记录。
- GET /api/sample：CC BY 4.0公开示例。

每次只处理一个上传任务，忙时返回429。上传音频使用随机文件名，后续请求会清理超过1小时的音频。停机时不会后台定时清理，需按部署需要增加定时清理。服务错误不向客户端暴露内部路径。

## 已知限制

Dockerfile尚需在实际Linux/Docker环境构建验证。Windows依赖锁文件不能直接当作Linux锁文件。构建需要可访问Python与PyTorch下载源。模型及扰动随项目提供，本地推理不依赖外部付费API。
