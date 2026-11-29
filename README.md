# project-model-weights

PCB 缺陷检测项目的**当前有效模型权重**备份仓库（私有）。

本仓库只保留仍在使用的权重与其配套配置/划分/评测记录，**不含**历史实验、epoch 快照、数据集图片、日志或本地缓存。
权重文件不进入 Git 树，统一以 **GitHub Release 附件**（`current-weights-v1`）形式提供，不使用 Git LFS。

## 下载

Release 页面：<https://github.com/Faputaaaaaa/project-model-weights/releases/tag/current-weights-v1>

| 附件名 | 系列 | 用途 | 大小 |
| --- | --- | --- | --- |
| `overnight_20260927_best_model.pth` | 瓶身（xinpaide，2 类） | **当前默认模型**（`config.default_ckpt` 指向） | 141.86 MB |
| `pcb_sahi_w960_best_model.pth` | PCB（6 类） | PCB 主线最优（SAHI 960） | 141.82 MB |
| `pcb_sahi_w800_best_model.pth` | PCB（6 类） | 有效候选（SAHI 800，960 的前一档） | 141.82 MB |
| `pcb_baseline_resize1024_best_model.pth` | PCB（6 类） | 对照基线（resize 1024，倍数对比用） | 141.82 MB |

下载后校验：

```bash
sha256sum <文件名>      # Windows: certutil -hashfile <文件名> SHA256
```

预期值与 `weights_manifest.md` 中记录一致。

## 仓库内容

```
README.md            本文件
weights_manifest.md  每个权重的清单：原始路径、时间、大小、SHA256、类别顺序、配套文件、选择理由
configs/             4 份训练配置快照（config_*.json）
splits/              数据划分：xinpaide_split.json（瓶身 80/20）、pcb_split.json（PCB 板级隔离）
reports/             训练报告与评测记录（TRAIN_REPORT / val_metrics / eval_*.json）
classes/             类别顺序定义：xinpaide_classes.txt、pcb_classes.txt
```

## 明确不在本仓库的内容

- `latest.pth`（断点续训用，非常规推理入口）
- `epoch_*.pth` 及各轮中间快照
- 已停用的旧实验（2026-06 ~ 2026-08 的 43 个 `exp_*` 目录权重）
- 数据集图片、`data/`、`images/`、`.venv/`、`logs/`、缓存
- 任何 `.env`、token、密钥、个人隐私信息

## 使用注意

1. 类别顺序必须与权重严格一致：PCB 6 类顺序为
   `missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper`；
   瓶身 2 类为 `missing, dirty`（代码侧 YOLO id 映射为 1→missing、2→dirty）。
2. 推理入口统一走 `sahi_inference.sahi_inference_image()`；权重加载优先级：
   显式入参 > 环境变量 `SAHI_MODEL_PATH` > `config.default_ckpt`。
3. PCB 权重需以 `config.set_profile('pcb')` 方式加载，否则类别表不匹配。
4. 权重按原样归档，未做任何反序列化、转换或重新保存。
