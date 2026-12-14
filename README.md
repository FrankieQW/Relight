# TokenLight FLUX Kontext

这是从原工程中剥离出的独立 FLUX.1-Kontext-dev LoRA + LightingTokenEncoder 工程。

训练样本从线性渲染 pass 合成。漫反射任务按倍率调整原图已有的漫反射分量，点光源和场景灯具
任务按灯光 pass 的总亮度补偿换色，再应用强度倍率。场景灯具任务以只开启所选灯具的图像为输入。

安装、权重、数据、训练、恢复和推理说明见 [GUIDE.md](GUIDE.md)。
