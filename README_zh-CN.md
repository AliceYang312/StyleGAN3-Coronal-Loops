# 怎么运行：训练、测试和显存不够时的改法

下面假设你已经装好环境和依赖，并激活了对应的 Python 环境。所有命令都在项目根目录运行，也就是能看到 `train.py`、`test.py` 的那个文件夹。数据直接使用仓库自带的 `data_train_test_gray`。

如果想一次完成训练和测试，直接看第 4 节，不用先跑第 1 节。

## 1. 只想从头训练（train from scratch）

运行下面这条完整命令：

```bash
python train.py \
  --outdir=./training-runs \
  --cfg=stylegan3-t \
  --data=./data_train_test_gray/train \
  --test-data=./data_train_test_gray/test \
  --gpus=1 \
  --batch=4 \
  --batch-gpu=2 \
  --mbstd-group=2 \
  --gamma=8 \
  --metrics=none \
  --aug=noaug \
  --kimg=100 \
  --tick=4 \
  --snap=10 \
  --seed=0 \
  --cutoff-start=8 \
  --cutoff-end=11 \
  --cutoff-scale=1.0
```

这会用 **1 张 NVIDIA GPU，从零开始训练一次**，训练到 100 kimg。它不会读取旧模型继续训练，也不会运行九组实验。

训练结果保存在 `training-runs/` 下新建的文件夹里。完成后，其中的 `network-snapshot-000100.pkl` 就是用于测试的模型文件。

这里的 `--test-data` 用于训练过程中的预览；这条命令不会自动执行第 3 节的独立测试。

## 2. 只有 1 张 GPU，显存不够怎么办？

如果出现 `CUDA out of memory`，先在上面的训练命令里改这两个参数：

- 把 `--batch-gpu=2` 改成 `--batch-gpu=1`。
- 同时把 `--mbstd-group=2` 改成 `--mbstd-group=1`。

`--gpus=1` 和 `--batch=4` 先保持不变。这样每次只让显卡处理 1 张图，分几次累积梯度，再更新模型。注意：`--batch-gpu=2` 指每次处理 2 张图，不是需要 2 张 GPU。

如果还想把总 batch 也降到 1，可以再把 `--batch=4` 改成 `--batch=1`。此时这三个参数应该一起是：

```text
--batch=1
--batch-gpu=1
--mbstd-group=1
```

这是要修改的参数列表，不是单独运行的命令；在第 1 节的完整命令里替换对应数值即可。不要只把 `--batch` 改成 1，却保留另外两个参数为 2。

这些改动可能影响训练效果。如果每次只处理 1 张图仍然显存不足，继续减 batch 就没有余地了，还需要检查是否有其他程序占用显存，以及显卡能否容纳这个模型。

## 3. 已经有训练好的模型，只想单独测试

先找到训练得到的 `.pkl` 模型文件。把下面 `--network` 后面引号里的整段路径换成它的实际路径，然后运行：

```bash
python test.py \
  --network="./training-runs/你的训练目录/network-snapshot-000100.pkl" \
  --test-data=./data_train_test_gray/test \
  --outdir=./test-results \
  --batch-gpu=1 \
  --seed=0
```

这里的“你的训练目录”需要替换，不要原样复制。测试时每次处理 1 张图，减少显存占用。

生成的图片保存在 `test-results/generated/`，mask、真实图和生成图的并排对比保存在 `test-results/comparisons/`。这一步只生成和对比图片，不会继续训练。

`test-results` 必须不存在或为空。如果之前已经测试过，可以把 `--outdir` 换成 `./test-results-2`，保留上一次结果。

## 4. 想从头训练，并在结束后自动测试

只运行这一条：

```bash
bash run_local.sh
```

它会按第 1 节的配置训练一次，训练结束后自动找到本次的模型文件，再运行测试。结果统一保存在 `training-runs/local/` 下新建的文件夹里，不需要手动找模型路径。

如果显存不够，用下面这条代替：

```bash
bash run_local.sh --batch-gpu 1 --mbstd-group 1 --test-batch 1
```

这会保留总 batch 为 4，让训练和测试每次都只处理 1 张图。如果还要把总 batch 降到 1，在这条命令末尾再加 `--batch 1`。

上面两条选一条运行即可。每执行一次 `run_local.sh`，都会新开一次从头训练。
