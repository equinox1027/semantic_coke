# Token Baseline 密集 Checkpoint 评估流程

本文档记录 CoKE 风格 token probability baseline 的完整命令。前提是已经生成好 train/validation 的 signals：

```text
outputs/trivia_train_5000_g10_signals.pkl
outputs/trivia_val_1000_g10_eval_signals.pkl
outputs/trivia_val_1000_g10_eval_labeled.pkl
```

其中 validation 的 `eval_signals` / `eval_labeled` 是多个方法共用的评估集，不属于 token baseline 或 semantic entropy 某一个方法。如果还没有生成 validation 评估集，先运行 `SEMANTIC_DENSE_EVAL.md` 里的“多卡生成共用 Validation Signals”和“构造共用 Validation Labeled 数据”两节。

## 1. 构造 Token Baseline 训练数据

token baseline 使用 CoKE 原始思路：按 token 概率信号排序，默认取高置信 top 20% 作为 `know`，低置信 bottom 10% 作为 `unknow`。

conda activate semantic_uncertainty
proxy on

```bash
cd /home/gyzj/project/semantic_coke

python scripts/build_training_data.py \
  --signals outputs/trivia_train_5000_g10_signals.pkl \
  --output outputs/trivia_train_5000_g10_token_train.pkl \
  --labeled_output outputs/trivia_train_5000_g10_token_labeled.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy token \
  --token_signal_col pred_minprobs \
  --token_known_fraction 0.2 \
  --token_unknown_fraction 0.1 \
  --max_token 250
```

检查训练数据规模：

```bash
python scripts/inspect_training_data.py outputs/trivia_train_5000_g10_token_train.pkl
```
## 2. 共用 Validation 评估集

token baseline 不单独生成 validation 数据，直接复用：

```text
outputs/trivia_val_1000_g10_eval_labeled.pkl
```

这份文件在 `SEMANTIC_DENSE_EVAL.md` 的“构造共用 Validation Labeled 数据”中生成。后续和 semantic entropy 方法对比时，两种方法都应该使用同一份 validation eval labeled 文件。

## 3. 4 卡 LoRA 训练并密集保存 Checkpoint

建议先跑 1000 步，每 20 步保存一个 checkpoint，共约 50 个 checkpoint。LoRA checkpoint 较小，适合这种密集评估。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_train_5000_g10_token_train.pkl \
  --output_dir ckpts/token_lora_trivia_train_5000_g10_dense \
  --use_lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --learning_rate 3e-5 \
  --max_steps 1000 \
  --save_steps 20 \
  --save_total_limit 100
```

如果端口冲突，使用：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29501 scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_train_5000_g10_token_train.pkl \
  --output_dir ckpts/token_lora_trivia_train_5000_g10_dense \
  --use_lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --learning_rate 3e-5 \
  --max_steps 1000 \
  --save_steps 20 \
  --save_total_limit 100
```

## 4. 批量评估所有 Checkpoint

该命令会扫描：

```text
ckpts/token_lora_trivia_train_5000_g10_dense/checkpoint-*
```

并在同一份 validation labeled 数据上评估。下面的命令会启动 4 个进程，分别绑定到 4 张卡，每个进程只评估一部分 checkpoint，最后合并 `checkpoint_metrics.csv` 和 `checkpoint_metrics.jsonl`。

运行前先确认 checkpoint 目录存在：

```bash
ls ckpts/token_lora_trivia_train_5000_g10_dense/checkpoint-* | head
```

如果这里提示 `No such file or directory`，说明训练输出目录不在 `ckpts/token_lora_trivia_train_5000_g10_dense`，需要把下面命令里的 `--checkpoint_dir` 改成训练时真实的 `--output_dir`。

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/token_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_token_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16
```

主终端只负责启动 4 个子进程和最终合并结果，所以不会像单进程脚本一样持续打印进度条。每个进程的详细进度会写到日志文件：

```text
outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/shards/shard_0.log
outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/shards/shard_1.log
outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/shards/shard_2.log
outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/shards/shard_3.log
```

新开一个终端，用 `tail -f` 查看某个进程的实时进度：

```bash
tail -f outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/shards/shard_0.log
```

也可以同时看 4 个进程的日志末尾：

```bash
tail -f outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/shards/shard_*.log
```

如果评估中断，修复后可用 `--skip_existing` 续跑：

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/token_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_token_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16 \
  --skip_existing
```

## 5. 画 Loss 和评估指标曲线

```bash
python scripts/plot_checkpoint_curves.py \
  --metrics_csv outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/checkpoint_metrics.csv \
  --trainer_state ckpts/token_lora_trivia_train_5000_g10_dense/trainer_state.json \
  --output_dir outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/plots
```

输出目录：

```text
outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/plots/
```

主要图片：

```text
training_loss.png
known_acc.png
unknown_acc.png
score.png
overall_accuracy.png
abstain_rate.png
wrong_rate.png
known_unknown_score_combined.png
```

其中 `known_unknown_score_combined.png` 会把 `Known Acc`、`Unknown Acc`、`Score` 三条曲线画在同一张图里。

## 6. 清理多余 Checkpoint

确认 `checkpoint_metrics.csv` 和曲线无误后，可以只保留：

- 每 100 步 checkpoint
- `Score` 最好的 checkpoint
- 最后一个 checkpoint

其余 checkpoint 会被删除。

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/token_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_token_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16 \
  --skip_existing \
  --keep_every 100 \
  --keep_best_by Score \
  --keep_last \
  --delete_unkept_checkpoints
```

## 7. 查看最佳 Checkpoint

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/checkpoint_metrics.csv")
best = df.sort_values("Score", ascending=False).iloc[0]
print(best[["step", "checkpoint", "Known Acc", "Unknown Acc", "Score", "overall_accuracy", "abstain_rate", "wrong_rate"]])
PY
```

## 8. 与 Semantic Entropy 方法对比

如果 semantic entropy 方法的密集评估结果已经生成，可以直接比较两个 csv。两个方法应使用同一份 `outputs/trivia_val_1000_g10_eval_labeled.pkl` 评估：

```bash
python - <<'PY'
import pandas as pd

semantic = pd.read_csv("outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/checkpoint_metrics.csv")
token = pd.read_csv("outputs/checkpoint_eval_token_lora_trivia_val_1000_g10/checkpoint_metrics.csv")

print("Semantic best:")
print(semantic.sort_values("Score", ascending=False).iloc[0][["step", "Known Acc", "Unknown Acc", "Score", "abstain_rate", "wrong_rate"]])

print("\nToken baseline best:")
print(token.sort_values("Score", ascending=False).iloc[0][["step", "Known Acc", "Unknown Acc", "Score", "abstain_rate", "wrong_rate"]])
PY
```
