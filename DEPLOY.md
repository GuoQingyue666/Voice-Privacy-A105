# 本地启动与华为云交付

## 本机一键启动

在项目目录打开PowerShell：

```powershell
.\run.ps1 -m uvicorn server:app --host 127.0.0.1 --port 8000
```

浏览器访问 http://127.0.0.1:8000 。默认使用CPU演示，不占用训练显卡。需要GPU时，在启动前设置 `$env:UAP_DEVICE='cuda'`。

## 华为云部署方案（尚未实际部署）

当前没有华为云控制台访问、实例地址或SSH认证信息。以下是可执行的部署材料，不是云端验收凭证。

1. 选择Linux x86_64 ECS。先以4 vCPU / 8GB内存作为小流量演示的候选规格；这是起始建议，不是云端实测承诺。系统盘建议40GB以上，依赖安装和模型都需要空间。本项目训练已可在本地4060上完成，不必长期租GPU。
2. 安装 Docker 和 curl，上传新版项目包并解压。保留 web、demo、cache/ecapa、runs 下的 JSON 和两套权重。不要上传原始训练语料或 Windows 虚拟环境。

首次部署可在解压后的 voice-privacy 目录运行以下命令。它会构建容器、启动并检查三组真实预测和 WAV 下载。若已有同名容器或端口占用，请先核实原有服务。保留日志作为录屏依据。

```bash
set -o pipefail
bash deploy.sh 2>&1 | tee a105-deploy.log
```
3. 如果选择手动部署，可用以下命令替代上面的脚本。

```sh
docker build -t voice-privacy:a105 .
docker run -d --name voice-privacy --restart unless-stopped -p 127.0.0.1:8000:8000 voice-privacy:a105
curl http://127.0.0.1:8000/health
```

4. 初次验收可通过SSH隧道访问（将占位地址替换为实际实例地址）：

```sh
ssh -N -L 18000:127.0.0.1:8000 user@YOUR_ECS_IP
```

随后本地浏览器访问 http://127.0.0.1:18000 。这个端口与本机演示区分。若需要公网访问，请配置 HTTPS 和访问控制。

5. 上传公开示例，确认处理、播放、下载和实验表都正常；保存实例信息、部署日志和真实验收截图。

## 接入课程前端的API

- GET /health：服务与扰动文件状态；这不是模型实际推理通过证明。
- POST /api/protect：multipart文件字段file，WAV/FLAC，10MB以内，0.4–30秒，至多双声道。
- 返回original/protected音频地址、snr_db、cosine_similarity、seconds、duration和波形包络。
- GET /api/results：实际实验记录。
- GET /api/sample：CC BY 4.0公开示例。

每次只处理一个上传任务，忙时返回429。上传音频使用随机文件名，后续请求会清理超过1小时的音频。停机时不会后台定时清理，需按部署需要增加定时清理。服务错误不向客户端暴露内部路径。

## 已知限制

Dockerfile尚需在实际Linux/Docker环境构建验证。Windows依赖锁文件不能直接当作Linux锁文件。构建需要可访问Python与PyTorch下载源。模型及扰动随项目提供，本地推理不依赖外部付费API。
