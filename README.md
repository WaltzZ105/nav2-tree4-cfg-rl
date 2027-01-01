# Tree4 · CFG-GRPO 与 SACA

[RL 输入与 CFG7200 权重](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-cfg-rl-data/tree/8c6ea7368067423b28e87412215d7a204ce9f1a0) · [第一阶段原树](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220) · [R2R-CE 评测集](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval1839-20261229)

从第一阶段第 7,200 步的 Tree4 权重出发，对同一条指令、同一起点分别用四个 CFG 系数采样。每条轨迹内的 `w` 固定。训练比较四条轨迹的表现，评测只用 `w=1.5`。

本仓库对应项目实验 `saca-1230-01`。主入口是 [saca/build.py](saca/build.py)，它用 [grpo](grpo) 中的 F04 源码、[SACA 训练逻辑](saca) 和 [导航网格专家](expert) 生成独立运行目录。请从下方入口启动，直接运行 `grpo/train.py` 会缺少生成步骤。

**数据范围**　HF 包含三轮路线池、筛选结果、回放清单、512 格映射和起点权重。原实验首轮复用了 532 组共 2,128 条历史 rollout。它们的轨迹、特征缓存、评分和 RL 训练后权重未随包上传。`--fresh` 从同一起点重新采集，沿用原设置，实际轨迹、训练样本和指标可能不同。已有完整归档时可[复用原首轮](#reuse)。

## 1. 只检查数据

本代码仓库和配套的 RL 数据集均可免登录下载。第 3 节的独立数据集和第三方模型可能需要单独申请权限。以下命令使用 Bash，在同一终端中执行。

只核对清单时可跳过 `cfg7200.pt`。在 `hf download` 命令末尾加 `--include rl-inputs.zip`，跳过外层 `sha256sum`，并从最后一条命令中去掉 `--checkpoint "$NAV2_RL_INIT"`。解包后仍会核对所有内部文件的摘要。

```bash
export EXP="$HOME/tree4-rl"
mkdir -p "$EXP" && cd "$EXP"
git clone https://github.com/WaltzZ105/nav2-tree4-cfg-rl.git
cd nav2-tree4-cfg-rl
export NAV2_RL_REPO="$PWD"
export NAV2_RL_INPUTS="$EXP/inputs/unpacked"
export NAV2_RL_INIT="$EXP/inputs/cfg7200.pt"
hf download WaltzZ105/nav2-tree4-cfg-rl-data --repo-type dataset \
  --revision 8c6ea7368067423b28e87412215d7a204ce9f1a0 --local-dir "$EXP/inputs"
(cd "$EXP/inputs" && sha256sum -c SHA256SUMS)
python3 -m zipfile -e "$EXP/inputs/rl-inputs.zip" "$NAV2_RL_INPUTS"
python3 -B tools/check_inputs.py --inputs "$NAV2_RL_INPUTS" --checkpoint "$NAV2_RL_INIT"
```

[检查脚本](tools/check_inputs.py) 仅用 Python 标准库。它逐文件核对 SHA-256，再执行原筛选逻辑并复算回放行号和空指令位置。完整 RGB、标签与导航网格由第 4 节的 `prepare` 检查。

| 每轮数据 | 数量与用途 |
|---|---|
| `pools/roundN.json.gz` | 2,004 个候选。三轮合计排除 45 个 RxR 项，再交替配对、截断 |
| `eligible/roundN.jsonl.gz` | 每轮 970 条 R2R 和 970 条英文 RxR。三轮共 5,820 条不同指令、61 个训练场景 |
| `replay/roundN.jsonl.gz` | 从 2,892,312 个第一阶段样本中无放回抽取 10,240 个，含 1,024 个空指令位置。`idx` 指原树行号，`sha` 为各帧摘要 |
| `metadata.json` | 场景清单、每轮计数、随机种子和版本信息 |

三轮回放共 30,720 个不同样本，占第一阶段样本的 1.062%，覆盖 18,556 条不同指令。完整专家轨迹覆盖率未统计。每轮 51,200 个训练位置中，回放占 20%。5,820 是可选指令总数，实际使用组数见各轮 `schedule.json`。

## 2. 训练配置

| 项目 | 本次设置 |
|---|---|
| 策略 | Qwen3.5-4B + LoRA（r=8，α=16）+ Tree4 导航头。最多 8 张历史图和当前图，512 个候选格，每格 121 类合法四步动作 |
| 采集 | 同一组 `w ∈ {0.5, 1.0, 1.5, 2.0}`，每个值 1 条。落点和动作采样温度均为 0.25。CFG 只作用于落点 logits |
| 组数 | 每轮先采 500 组。保留组数不足 350 或训练位置不足 40,960 时，每次补 32 组 |
| 更新 | 每卡 80 × 4 卡 × 累积 1 = 320。每步 256 个策略或修复位置 + 64 个原树监督位置。每轮 160 步，3 轮共 480 步 |
| 优化 | AdamW，固定学习率 6e-7，裁剪区间 [0.8, 1.2]，回放损失系数 0.2。冻结 CFG7200，以同一 w 算联合 KL，从优势中扣除 0.04 × KL，KL 本身不传梯度 |
| 评测 | 每轮末次权重，R2R-CE val-unseen 1,839 条，贪心解码，最多 400 个原子动作，执行 STOP 且终点距离严格小于 3 米计成功 |

**训练信号**　组内有成功轨迹时，按成功与否计算相对优势。对于过半才出现地标匹配偏离的失败轨迹，从对应动作块开头最多重试 3 次，只模仿首次成功的新后缀。四条均失败时，取过程分最高的一条和两条相似失败轨迹作比较，学习偏离前的完整动作块，在偏离处用专家验证过的候选集合纠正原动作。地标匹配低可能来自识别误差。

[分组和偏离规则](saca/saca_rules.py) · [损失](saca/saca_loss.py) · [视觉评分](saca/saca_pgsa.py) · [原始配置](grpo/config.json)

本项目参考 [SACA](https://arxiv.org/abs/2603.09740) 的过程评分和轨迹修复思路。四个 w、按决策位置采样、`m=2`、Tree4 专家、评分模型及 `--guard` 均按本项目配置。`--guard` 清除同一历史下相同动作的冲突优势，并抑制失败 STOP 和正在纠正的动作获得正优势。实际运行配置以生成的 `code/config.json` 为准。

## 3. 完整运行需要的环境和资产

Linux，四张获分配的 A800，物理编号 0–3，CUDA 13 工具链、Python 3.12、Conda、Git、`flock`、`libzstd` 和可用的无头 EGL。训练使用 PyTorch 2.9.1，模拟器单独用 Python 3.9 和 Habitat 0.2.4。完整依赖在 [安装脚本](tools/install.sh) 和 [版本清单](tools/requirements.txt)。

```bash
cd "$NAV2_RL_REPO"
python3.12 -m venv "$EXP/robotwin"
source "$EXP/robotwin/bin/activate"
bash tools/install.sh
bash tools/install_sim.sh "$EXP/sim"
source "$EXP/sim/use-sim.sh"
export MAX_PIXELS=1003520 IMAGE_MIN_TOKEN_NUM=4 MIN_PIXELS=4096
(cd saca && OMP_NUM_THREADS=1 python -B -m unittest -v test_saca)
```

已有相同版本的原树、评测目录或本地模型时，直接将对应变量指向已校验的目录。原树下载和解包建议预留约 500 GB，在最终位置解包。RL 回放仅取原树。评测场景和训练场景分开存放。

```bash
export NAV2_DATA="$EXP/tree4-data"
export NAV2_EVAL_SCENES="$EXP/r2r-val"
export NAV2_MODEL="$EXP/models/Qwen3.5-4B"
hf download WaltzZ105/nav2-tree4-r2-simplevln-20261220 --repo-type dataset \
  --revision 4f505ea9dcaff6b22b6efb592eeaec257de04f00 --local-dir "$EXP/tree-packets"
(cd "$EXP/tree-packets" && test -f UPLOAD_COMPLETE.json && sha256sum -c SHA256SUMS)
python "$EXP/tree-packets/unpack.py" --out "$NAV2_DATA"

hf download WaltzZ105/nav2-tree4-r2r-eval1839-20261229 r2r1839.tar --repo-type dataset \
  --revision c33edbd4dcb59cc0b9fa66ecdca6e4236ae1a09a --local-dir "$EXP/eval-packets"
python -B tools/prepare_eval.py "$EXP/eval-packets" "$NAV2_EVAL_SCENES"
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir "$NAV2_MODEL"
```

以下是四个冻结评分模型的下载示例。需要事先取得对应访问权限。原机评分模型的具体提交未能核实，下载新版本可能改变地标分数。`prepare` 会保存每个本地模型的文件摘要，断点恢复时核验。

```bash
hf download Qwen/Qwen3-0.6B --local-dir "$EXP/models/qwen"
hf download openai/clip-vit-large-patch14 --local-dir "$EXP/models/clip"
hf download IDEA-Research/grounding-dino-base --local-dir "$EXP/models/dino"
hf download facebook/sam3 --local-dir "$EXP/models/sam3"
python - <<'PY'
import json, os
from pathlib import Path
base = Path(os.environ["EXP"])
paths = {k: str(base / "models" / k) for k in ("qwen", "clip", "dino", "sam3")}
(base / "models.json").write_text(json.dumps(paths, indent=2))
PY
```

## 4. 生成、预检、训练

准备已获授权的 MP3D 训练场景，每个场景包含 `<场景>/<场景>.glb` 和同名 `.navmesh`。训练场景未打包。`NAV2_RL_STORE` 必须是与运行目录分属不同文件系统的私有持久盘。启动前检查剩余空间、inode、GPU 编号和进程。调度器会等四张指定卡全部空闲。

```bash
# 替换以下两个目录和四个 UUID，按物理编号 0、1、2、3 排列
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv
export NAV2_TRAIN_SCENES=/path/to/authorized/train/mp3d
export NAV2_RL_STORE=/path/to/private/persistent/rl
export NAV2_RL_GPUS='GPU-uuid0,GPU-uuid1,GPU-uuid2,GPU-uuid3'
export RUN="$EXP/saca-01"
mkdir -p -m 700 "$NAV2_RL_STORE"
cd "$NAV2_RL_REPO"
python -B saca/build.py "$RUN" --stage 3 --m 2 --guard --models "$EXP/models.json"
bash "$RUN/robotwin" code/saca_entry.py prepare --fresh
```

看到 `Preflight complete. No training started.` 后再执行训练。`prepare` 会核对路线、回放、场景、模型与评测文件。运行目录必须是全新的 `saca-*`，每次新实验用不同名称。

```bash
bash "$RUN/robotwin" code/saca_entry.py train --fresh
```

<a id="reuse"></a>
**复用原首轮**　仅在持久盘已有完整 `formal03/collector`、`collector.json`、`formal03/round1` 及逐决策特征缓存时使用。上面两次调用中的 `--fresh` 都替换为 `--archive "$NAV2_RL_STORE/formal03/round1" --reuse-first`。程序校验原策略、种子、路线顺序、采样器和轨迹，重新评分。旧优化器和旧优势不会传入。一个运行目录不能混用两种模式。

## 5. 结果与恢复

输出根目录为 `$NAV2_RL_STORE/$(basename "$RUN")`。每个 `roundN` 中查看以下文件。

| 文件 | 内容 |
|---|---|
| `groups/000/w1.5/trace.json`、`saca/000/scores.json` | 动作和位姿、逐步视觉证据、偏离点、专家候选 |
| `schedule.json`、`updates/training.csv` | 实际采样顺序、逐步损失和训练统计 |
| `updates/latest.json` | 最近可恢复目录和摘要，对应 `nav2.pt` 与 `resume.pt`。第 1 步及之后每 10 步保存 |
| `eval-w1.5/VERIFIED.json`、`COMPLETE.json` | 本轮评测与权重标识。三轮全部结束后输出根目录另有 `COMPLETE.json` |

中断后保留运行目录和持久盘，恢复相同的环境变量，用相同模式重跑 `train`。不要重新生成同名目录。代码会核对父权重、采样表和断点。`$RUN/STOP` 存在时调度器停止推进。

[原始文件指纹](upstream.json) 和 [打包后构建清单](saca/inputs.json) 用于追溯移植改动。发布版把原机路径、GPU UUID 和模型目录改为外部配置，增加 `--fresh` 与 HF 清单比对。代码已做 CPU 单元测试与配置构建检查，未在新机器上重跑整轮训练。

仅用于获许可的研究。使用 [Matterport3D](https://niessner.github.io/Matterport/)、[VLN-CE](https://github.com/jacobkrantz/VLN-CE)、[RxR](https://github.com/google-research-datasets/RxR) 和各模型时，请遵守对应的访问与使用条款。
