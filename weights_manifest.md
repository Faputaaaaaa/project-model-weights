# weights_manifest

归档范围：**当前有效权重**（默认模型 + 在用系列 best + 有效候选），共 4 个文件，均以 Release 附件 `current-weights-v1` 发布。
盘点时间：2026-11-29。原始路径前缀统一为 `D:\deeplearning\learn\项目\`。

---

## 1. 全部权重盘点（experiments/ 下 50 个 best_model.pth + 8 个 latest.pth，共 58 个 / 4.15 GB）

按修改时间倒序，仅列 2026-11 以来的 15 个（PCB 阶段）；更早的 43 个 `exp_*`（2026-06-20 ~ 2026-08-12，46.7~71.2 MB 各一）已停用，未列明细，仅统计。

| 实验目录 | 文件 | 修改时间 | 大小 | 配置 | 报告/指标 | 是否默认 | 处置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pcb_resize1536 | best_model.pth | 2026-11-27 12:11 | 139.80 MB | config_20261127_114406 / 114501 | 无（训练日志止于第 4 轮，未完成） | 否 | 排除（未训练完，无评测） |
| pcb_resize1536 | latest.pth | 2026-11-27 12:11 | 139.80 MB | 同上 | 无 | 否 | 排除（latest） |
| pcb_sahi_w960 | latest.pth | 2026-11-26 23:13 | 141.80 MB | config_20261125_225022 | pcb_eval_sahi_w960_latest.json（mAP50 0.7760） | 否 | 排除（latest，断点续训用） |
| pcb_sahi_w960 | **best_model.pth** | 2026-11-26 22:24 | 141.82 MB | config_20261125_225022 | pcb_eval_sahi_w960_best.json（mAP50 0.7707） | 否 | **入选（PCB 主线）** |
| pcb_sahi_w800 | latest.pth | 2026-11-25 08:24 | 141.80 MB | config_20261124_154631 | mAP50 0.7403 | 否 | 排除（latest） |
| pcb_sahi_w800 | **best_model.pth** | 2026-11-25 03:22 | 141.82 MB | config_20261124_155447 | eval_sahi_w800_confirm_best.json（0.6777） | 否 | **入选（有效候选）** |
| pcb_sahi_w800_s2 | best/latest | 2026-11-21 10:02 | 141.80 MB | config_20261121_015947 | eval_sahi_w800_s2_best.json（0.6339） | 否 | 排除（多种子稳定性验证，低于主线） |
| pcb_sahi_w640 | best/latest | 2026-11-20 16:47 | 141.80 MB | config_20261120_164718 | eval_sahi_w640_best.json（0.6293） | 否 | 排除（消融中间档，已被 960 覆盖） |
| pcb_sahi_w512 | best/latest | 2026-11-20 07:57 | 141.80 MB | config_20261120_173927 | eval_sahi_w512_best.json（0.5858） | 否 | 排除（消融起点，已被 960 覆盖） |
| pcb_baseline_resize1024 | latest.pth | 2026-11-19 00:27 | 141.80 MB | config_20261118_225525 | eval_resize_latest.json（0.2969） | 否 | 排除（latest） |
| pcb_baseline_resize1024 | **best_model.pth** | 2026-11-19 00:12 | 141.82 MB | config_20261118_225525 | eval_resize.json（mAP50 0.3006） | 否 | **入选（对照基线）** |
| overnight_20260927 | latest.pth | 2026-09-27 03:49 | 141.90 MB | config_20260927_013824 | val_metrics.json | 否 | 排除（latest） |
| overnight_20260927 | **best_model.pth** | 2026-09-27 03:13 | 141.86 MB | config_20260927_013824 | TRAIN_REPORT.md + val_metrics.json（mAP 0.7788） | **是** | **入选（默认模型）** |
| 43 个 `exp_20260620_*` ~ `exp_20260812_093621` | best_model.pth | 2026-06-20 ~ 2026-08-12 | 45.9~71.2 MB | 无 config_*.json | 无 TRAIN_REPORT/val_metrics | 否 | 全部排除（已停用的历史实验） |

`config.default_ckpt` 当前取值：`experiments\overnight_20260927\models\best_model.pth`（`config.py` L189）。

---

## 2. 入选权重明细

### 2.1 overnight_20260927 — 瓶身（xinpaide）默认模型

| 项 | 值 |
| --- | --- |
| 附件名 | `overnight_20260927_best_model.pth` |
| 原始路径 | `experiments\overnight_20260927\models\best_model.pth` |
| 修改时间 | 2026-09-27 03:13:56 |
| 大小 | 148,753,687 bytes（141.86 MB） |
| SHA256 | `993cc4418207838261ce8d5a3dadc12d23d3bad9f7d84580434b742eacb6bc89` |
| 类别顺序 | `missing`(YOLO id 1), `dirty`(YOLO id 2) → 共 2 类 |
| 配置 | `configs/overnight_20260927_config_20260927_013824.json` |
| Split | `splits/xinpaide_split.json`（按原图 80/20，seed=42） |
| 报告/指标 | `reports/overnight_20260927_TRAIN_REPORT.md`、`reports/overnight_20260927_val_metrics.json` |
| 训练口径 | SAHI 640 窗口 / stride 320，20 轮（training_log.csv 记录 20 行），batch 1，seed 42，NMS 0.5 |
| 指标 | mAP@0.5 = **0.7788**；missing AP 0.9175（P/R 0.95/0.95）；dirty AP 0.6400（P/R 0.80/0.80） |
| 角色 | **默认模型**（`config.default_ckpt` 指向，平台/推理默认加载） |
| 选择原因 | 唯一被代码默认引用的权重；瓶身两类的生产口径基线，mAP 0.7788 为该数据集历史最佳 |

### 2.2 pcb_sahi_w960 — PCB 主线最优

| 项 | 值 |
| --- | --- |
| 附件名 | `pcb_sahi_w960_best_model.pth` |
| 原始路径 | `experiments\pcb_sahi_w960\models\best_model.pth` |
| 修改时间 | 2026-11-26 22:24:12 |
| 大小 | 148,710,551 bytes（141.82 MB） |
| SHA256 | `f09499a527959b290e3122a2b4dfd39243f6150f477596a3ee6683605f55f418` |
| 类别顺序 | `missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper`（id 0~5） |
| 配置 | `configs/pcb_sahi_w960_config_20261125_225022.json` |
| Split | `splits/pcb_split.json`（板级隔离：train 541 / val 152，板 01/04~09 vs 10~12） |
| 报告/指标 | `reports/pcb_eval_sahi_w960_best.json`（best 权重）、`reports/pcb_eval_sahi_w960_latest.json`（latest 权重参考） |
| 训练口径 | SAHI 960 窗口 / stride 480，30 轮，batch 1，seed 42；resize 1024 基线 + pcb_cand anchor |
| 指标 | best_model.pth：**mAP50 = 0.7707**（missing_hole 0.923 / mouse_bite 0.843 / open_circuit 0.432 / short 0.771 / spur 0.785 / spurious_copper 0.870）；同实验 latest.pth 为 0.7760（STATUS 引用的 0.7760 即此权重，非 best） |
| 角色 | PCB 系列当前最优（主线） |
| 选择原因 | 512→640→800→960 单调消融的终点，2.58× 于基线；STATUS.md 标注为「最终主线数字」 |

### 2.3 pcb_sahi_w800 — 有效候选（上一档）

| 项 | 值 |
| --- | --- |
| 附件名 | `pcb_sahi_w800_best_model.pth` |
| 原始路径 | `experiments\pcb_sahi_w800\models\best_model.pth` |
| 修改时间 | 2026-11-25 03:22:12 |
| 大小 | 148,710,615 bytes（141.82 MB） |
| SHA256 | `03cc6cd3d00c76fe92d285b5a90b5ca008031b8d8b3b50e3462b2fbc7952d839` |
| 类别顺序 | 同 PCB：`missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper` |
| 配置 | `configs/pcb_sahi_w800_config_20261124_155447.json`（该目录有 7 份同轮配置快照，取最后一轮） |
| Split | `splits/pcb_split.json` |
| 报告/指标 | `reports/pcb_eval_sahi_w800_best.json`（0.6759）、`reports/pcb_eval_sahi_w800_confirm_best.json`（0.6777） |
| 训练口径 | SAHI 800 窗口 / stride 400，20 轮（training_log.csv 记录 20 行），seed 42 |
| 指标 | best_model.pth：**mAP50 = 0.6777**（confirm 评测；missing_hole 0.849 / mouse_bite 0.857 / open_circuit 0.455 / short 0.755 / spur 0.702 / spurious_copper 0.449）；同实验 latest.pth 为 0.7403 |
| 角色 | 候选版本（最近 1–2 个仍有效候选中最近的一档） |
| 选择原因 | 960 之前最后一档有效训练，仍在对比表中作为窗口消融的关键节点；与 960 差值可定位「窗口尺寸 vs 训练轮数」贡献 |

### 2.4 pcb_baseline_resize1024 — 对照基线

| 项 | 值 |
| --- | --- |
| 附件名 | `pcb_baseline_resize1024_best_model.pth` |
| 原始路径 | `experiments\pcb_baseline_resize1024\models\best_model.pth` |
| 修改时间 | 2026-11-19 00:12:54 |
| 大小 | 148,710,615 bytes（141.82 MB） |
| SHA256 | `bb5ff6e1787bc17e066e542016b7f53552e9855c0ad363c6585c83a1471dec09` |
| 类别顺序 | 同 PCB：`missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper` |
| 配置 | `configs/pcb_baseline_resize1024_config_20261118_225525.json`（目录内 2 份配置，取末期） |
| Split | `splits/pcb_split.json` |
| 报告/指标 | `reports/pcb_eval_resize.json`（整图 resize 模式，img 1024，无 SAHI） |
| 训练口径 | 整图 resize 1024（无 SAHI）+ pcb_cand anchor，日志记录 26 行；NMS 0.5 |
| 指标 | **mAP50 = 0.3006**（missing_hole 0.620 / mouse_bite 0.086 / open_circuit 0.457 / short 0.424 / spur 0.025 / spurious_copper 0.192） |
| 角色 | 对照基线（非默认） |
| 选择原因 | 所有 PCB 提升倍数（0.3006 → 0.7707，2.56×）与「分辨率 vs 滑窗」归因都以它为分母，缺它则结论不可复现 |

---

## 3. 选择与排除规则

入选（4 个）：`config.default_ckpt` 默认模型 1 个 + 在用系列 best 1 个（PCB 主线 w960）+ 仍有效候选 2 个（w800、baseline 对照）。

排除：
- `latest.pth`（5 个，均在上述实验内）：仅断点续训用，非推理入口；
- `pcb_resize1536`（best/latest）：训练在第 4 轮中断，无评测，不构成有效版本；
- `pcb_sahi_w512 / w640 / w800_s2`：消融中间档与多种子验证，结论已由 960 覆盖；
- 43 个 2026-06 ~ 2026-08 的 `exp_*`：已停用历史实验，且多数无 config/报告可对应；
- `epoch_*.pth`：不存在于本项目中（无该命名文件），也无上传。

未做任何权重加载/反序列化/格式转换，全部按字节原样归档；未使用 Git LFS。
