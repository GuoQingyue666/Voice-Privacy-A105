# 第三方来源与复用说明

- 论文：Karimov et al., Interspeech 2025，https://www.isca-archive.org/interspeech_2025/karimov25_interspeech.pdf 。核心方法独立实现，差异见REPORT.md。
- 作者仓库：https://github.com/AIRI-Institute/voice-uap ，核对commit 29a2d2fda9eb52ec9e71504ee1e7d986d52281d6；未将作者仓库打包冒充本项目代码。
- ECAPA权重及配置：https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb 。模型发布页标注Apache-2.0；随包附模型卡与许可证。权重由SpeechBrain发布。
- LibriSpeech：https://www.openslr.org/12 ，CC BY 4.0：https://creativecommons.org/licenses/by/4.0/ 。作者Vassil Panayotov、Guoguo Chen、Daniel Povey、Sanjeev Khudanpur。公开示例摘自该语料，经过响度预处理；protected.wav额外叠加训练扰动。具体原文件见demo/source.json。完整语料不放进交付压缩包。
- Whisper：https://github.com/openai/whisper ，MIT许可证。tiny.en仅用于评估，不随交付压缩包分发。
- PyTorch、torchaudio、SpeechBrain、NumPy、SciPy、SoundFile、pyloudnorm、FastAPI、Uvicorn、pystoi等为第三方依赖。安装时保留其包内许可证；本项目不变更其授权条款。

不要把这些预训练模型、公共语料或论文贡献写为本项目原创成果。
