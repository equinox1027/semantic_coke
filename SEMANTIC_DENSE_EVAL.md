# Semantic Entropy 密集 Checkpoint 评估流程

本文档记录 semantic entropy 方法从 signals 生成、训练数据构造、4 卡 LoRA 训练、并行评估 checkpoint 到画曲线的完整命令。

这里约定：

```text
outputs/trivia_train_5000_g10_signals.pkl
outputs/trivia_val_1000_g10_eval_signals.pkl
outputs/trivia_val_1000_g10_eval_labeled.pkl
```

其中 validation 的 `eval_signals` / `eval_labeled` 是多个方法共用的评估集，不属于某一个训练方法。后续 semantic entropy 和 token baseline 都应该用同一份 `outputs/trivia_val_1000_g10_eval_labeled.pkl` 做 checkpoint 评估。

```bash
conda activate semantic_uncertainty
cd /home/gyzj/project/semantic_coke
```

## 1. 多卡生成 Train Signals

训练集从 `trivia_qa` 的 `train` split 抽 5000 条。每题会生成 1 个低温主答案和 10 个高温采样答案，并计算 semantic entropy、正确性和 token probability 信号。

```bash
python scripts/generate_signals_multigpu.py \
  --dataset trivia_qa \
  --split train \
  --num_samples 5000 \
  --random_seed 10 \
  --model_name Llama-2-7b-chat \
  --model_max_new_tokens 50 \
  --low_temperature 0.1 \
  --num_generations 10 \
  --high_temperature 1.0 \
  --num_few_shot 5 \
  --gpu_ids 0,1,2,3 \
  --output outputs/trivia_train_5000_g10_signals.pkl \
  --csv_output outputs/trivia_train_5000_g10_signals.csv
```

查看单个 signals shard 的进度：

```bash
tail -f outputs/trivia_train_5000_g10_signals_shards/trivia_train_5000_g10_signals_shard0.log
```

也可以同时看 4 个 shard：

```bash
tail -f outputs/trivia_train_5000_g10_signals_shards/*.log
```

## 2. 多卡生成共用 Validation Signals

验证集从 `trivia_qa` 的 `validation` split 抽 1000 条。命名使用 `eval`，是为了强调这份数据后续会被 semantic entropy 和 token baseline 共用。

```bash
python scripts/generate_signals_multigpu.py \
  --dataset trivia_qa \
  --split validation \
  --num_samples 1000 \
  --random_seed 10 \
  --model_name Llama-2-7b-chat \
  --model_max_new_tokens 50 \
  --low_temperature 0.1 \
  --num_generations 10 \
  --high_temperature 1.0 \
  --num_few_shot 5 \
  --gpu_ids 0,1,2,3 \
  --output outputs/trivia_val_1000_g10_eval_signals.pkl \
  --csv_output outputs/trivia_val_1000_g10_eval_signals.csv
```

查看 validation signals 进度：

```bash
tail -f outputs/trivia_val_1000_g10_eval_signals_shards/trivia_val_1000_g10_eval_signals_shard0.log
```

## 3. 构造 Semantic Entropy 训练数据

semantic entropy 策略默认取低熵 20% 作为 `know` 候选、高熵 20% 作为 `unknow` 候选。低熵样本还会经过 correctness gate：只有主答案正确的低熵样本才作为 `know`；低熵但答错的样本默认会被改成 `unknow`，避免把“自信但错误”的答案训练成已知。

```bash
python scripts/build_training_data.py \
  --signals outputs/trivia_train_5000_g10_signals.pkl \
  --output outputs/trivia_train_5000_g10_semantic_train.pkl \
  --labeled_output outputs/trivia_train_5000_g10_semantic_labeled.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy semantic \
  --selection_policy quantile \
  --known_quantile 0.2 \
  --unknown_quantile 0.8 \
  --max_token 250
```

检查训练数据规模：

```bash
python scripts/inspect_training_data.py outputs/trivia_train_5000_g10_semantic_train.pkl
```

## 4. 构造共用 Validation Labeled 数据

这一步只需要做一次。输出的 `outputs/trivia_val_1000_g10_eval_labeled.pkl` 是评估用 labeled 数据，semantic entropy 和 token baseline 都共用它。

`--output` 这里会生成一个 tokenized 文件，但 checkpoint 评估真正使用的是 `--labeled_output`。

```bash
python scripts/build_training_data.py \
  --signals outputs/trivia_val_1000_g10_eval_signals.pkl \
  --output outputs/trivia_val_1000_g10_eval_tokenized_unused.pkl \
  --labeled_output outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy semantic \
  --selection_policy quantile \
  --known_quantile 0.2 \
  --unknown_quantile 0.8 \
  --max_token 250
```

检查 eval labeled 文件：

```bash
python scripts/inspect_training_data.py outputs/trivia_val_1000_g10_eval_labeled.pkl
```

## 5. 4 卡 LoRA 训练并密集保存 Checkpoint

建议先跑 1000 步，每 20 步保存一个 checkpoint，共约 50 个 checkpoint。LoRA checkpoint 较小，适合密集评估。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_train_5000_g10_semantic_train.pkl \
  --output_dir ckpts/semantic_lora_trivia_train_5000_g10_dense \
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
  --train_data outputs/trivia_train_5000_g10_semantic_train.pkl \
  --output_dir ckpts/semantic_lora_trivia_train_5000_g10_dense \
  --use_lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --learning_rate 3e-5 \
  --max_steps 1000 \
  --save_steps 20 \
  --save_total_limit 100
```

## 6. 4 卡并行评估所有 Checkpoint

该命令会扫描：

```text
ckpts/semantic_lora_trivia_train_5000_g10_dense/checkpoint-*
```

运行前先确认 checkpoint 目录存在：

```bash
ls ckpts/semantic_lora_trivia_train_5000_g10_dense/checkpoint-* | head
```

下面的命令会启动 4 个进程，分别绑定到 4 张卡，每个进程只评估一部分 checkpoint，最后合并 `checkpoint_metrics.csv` 和 `checkpoint_metrics.jsonl`。

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16
```

主终端只负责启动 4 个子进程和最终合并结果。每个进程的详细进度会写到日志文件：

cd /home/gyzj/project/semantic_coke
```bash
tail -f outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/shards/shard_0.log
```

也可以同时看 4 个进程的日志末尾：

```bash
tail -f outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/shards/shard_*.log
```

如果评估中断，修复后可用 `--skip_existing` 续跑：

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16 \
  --skip_existing
```

## 7. 画 Loss 和评估指标曲线

```bash
python scripts/plot_checkpoint_curves.py \
  --metrics_csv outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/checkpoint_metrics.csv \
  --trainer_state ckpts/semantic_lora_trivia_train_5000_g10_dense/trainer_state.json \
  --output_dir outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/plots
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

## 8. 清理多余 Checkpoint

确认 `checkpoint_metrics.csv` 和曲线无误后，可以只保留：

- 每 100 步 checkpoint
- `Score` 最好的 checkpoint
- 最后一个 checkpoint

其余 checkpoint 会被删除。

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16 \
  --skip_existing \
  --keep_every 100 \
  --keep_best_by Score \
  --keep_last \
  --delete_unkept_checkpoints
```

## 9. 查看最佳 Checkpoint

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/checkpoint_metrics.csv")
best = df.sort_values("Score", ascending=False).iloc[0]
print(best[["step", "checkpoint", "Known Acc", "Unknown Acc", "Score", "overall_accuracy", "abstain_rate", "wrong_rate"]])
PY
```

## 10. 与 Token Baseline 对比

token baseline 完成后，可以直接比较两个 csv。两个方法应使用同一份 `outputs/trivia_val_1000_g10_eval_labeled.pkl` 评估。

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

## 11. 平衡标签版（推荐）

如果你发现语义熵版 `abstain_rate` 偏高，可以改用 `balanced` 选择策略，把训练集 `know:unknow` 控制到接近 `6:4`，并优先把“错误样本”作为 unknown 候选，减少“高熵但答对”被训练成拒答。

### 11.1 构造 balanced 训练数据

```bash
python scripts/build_training_data.py \
  --signals outputs/trivia_train_5000_g10_signals.pkl \
  --output outputs/trivia_train_5000_g10_semantic_balanced_train.pkl \
  --labeled_output outputs/trivia_train_5000_g10_semantic_balanced_labeled.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy semantic \
  --selection_policy balanced \
  --known_quantile 0.2 \
  --unknown_quantile 0.8 \
  --target_known_fraction 0.6 \
  --unknown_candidate_policy wrong_only \
  --unknown_priority low_wrong_then_high_entropy \
  --max_token 250
```

检查比例是否接近 `6:4`：

```bash
python scripts/inspect_training_data.py outputs/trivia_train_5000_g10_semantic_balanced_train.pkl
```

### 11.2 4 卡 LoRA 训练（balanced 版本）

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_train_5000_g10_semantic_balanced_train.pkl \
  --output_dir ckpts/semantic_balanced_lora_trivia_train_5000_g10_dense \
  --use_lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --learning_rate 3e-5 \
  --max_steps 2000 \
  --save_steps 20 \
  --save_total_limit 100
```

### 11.3 4 卡并行评估（balanced 版本）

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_balanced_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_balanced_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16
```

### 11.4 与原 semantic 版对比

```bash
python - <<'PY'
import pandas as pd

orig = pd.read_csv("outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/checkpoint_metrics.csv")
balanced = pd.read_csv("outputs/checkpoint_eval_semantic_balanced_lora_trivia_val_1000_g10/checkpoint_metrics.csv")

print("Original semantic best:")
print(orig.sort_values("Score", ascending=False).iloc[0][["step", "Known Acc", "Unknown Acc", "Score", "overall_accuracy", "abstain_rate", "wrong_rate"]])

print("\nBalanced semantic best:")
print(balanced.sort_values("Score", ascending=False).iloc[0][["step", "Known Acc", "Unknown Acc", "Score", "overall_accuracy", "abstain_rate", "wrong_rate"]])
PY
```
