# Semantic Entropy 全量微调 Checkpoint 评估流程

本文档记录 semantic entropy 划分数据集上的全量微调流程。它复用 `SEMANTIC_DENSE_EVAL.md` 前 1-4 步已经生成的数据，不需要重新生成 signals 或重新构造训练/验证集。

需要已有这些文件：

```text
outputs/trivia_train_5000_g10_semantic_train.pkl
outputs/trivia_val_1000_g10_eval_labeled.pkl
```

```bash
conda activate semantic_uncertainty
cd /home/gyzj/project/semantic_coke
```

## 1. 确认复用数据

```bash
ls outputs/trivia_train_5000_g10_semantic_train.pkl
ls outputs/trivia_val_1000_g10_eval_labeled.pkl
```

如果缺少这些文件，先回到 `SEMANTIC_DENSE_EVAL.md` 执行第 1-4 步。

## 2. 4 卡 DeepSpeed ZeRO-3 全量微调

全量微调不要直接用普通 DDP。这里使用 `torchrun + DeepSpeed ZeRO-3 + bf16 + gradient checkpointing`，并且用 `--save_only_model` 避免保存 optimizer/scheduler/rng states。

命令里还加了 `--no_save_final_model`，避免训练结束后在 `output_dir` 根目录额外保存一份完整模型。这样主要磁盘占用来自 10 个 `checkpoint-*`，后面可以用清理脚本只保留最佳 checkpoint。

保存策略：

- `max_steps=2000`
- `save_steps=200`
- `save_total_limit=10`
- 共保存约 10 个 full checkpoints，每 200 步评估一次

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_train_5000_g10_semantic_train.pkl \
  --output_dir ckpts/semantic_full_trivia_train_5000_g10_dense \
  --torch_dtype bfloat16 \
  --deepspeed_config configs/deepspeed_zero3_bf16.json \
  --gradient_checkpointing \
  --save_only_model \
  --no_save_final_model \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --learning_rate 1e-5 \
  --warmup_steps 100 \
  --max_steps 2000 \
  --save_steps 200 \
  --save_total_limit 10
```

如果端口冲突：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29501 scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_train_5000_g10_semantic_train.pkl \
  --output_dir ckpts/semantic_full_trivia_train_5000_g10_dense \
  --torch_dtype bfloat16 \
  --deepspeed_config configs/deepspeed_zero3_bf16.json \
  --gradient_checkpointing \
  --save_only_model \
  --no_save_final_model \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --learning_rate 1e-5 \
  --warmup_steps 100 \
  --max_steps 1000 \
  --save_steps 200 \
  --save_total_limit 10
```

如果不加 offload 的 ZeRO-3 仍然 OOM，改用 CPU offload 配置。这个会更慢，但显存压力更小：

```bash
--deepspeed_config configs/deepspeed_zero3_bf16_offload.json
```

## 3. 可选：训练中查看 Eval Loss

训练中也可以每 200 步计算一次 validation loss。注意这不是 CoKE Score，只是语言模型 loss；真正的 `Known Acc`、`Unknown Acc`、`Score` 仍然建议训练后用 checkpoint evaluator 统一计算。

如果需要 eval loss，训练命令额外加：

```bash
  --do_eval_loss \
  --eval_data outputs/trivia_val_1000_g10_eval_tokenized_unused.pkl \
  --eval_steps 200
```

这里的 `--eval_data` 需要是 tokenized pickle。当前共用 validation labeled 文件不是 tokenized 训练格式，所以不能直接作为 eval loss 数据；`outputs/trivia_val_1000_g10_eval_tokenized_unused.pkl` 是 `SEMANTIC_DENSE_EVAL.md` 第 4 步顺手生成的 tokenized 文件。如果只关心 CoKE Score，可以跳过本节。

## 4. 4 卡并行评估 10 个 Full Checkpoints

该命令会扫描：

```text
ckpts/semantic_full_trivia_train_5000_g10_dense/checkpoint-*
```

运行前先确认 checkpoint 目录存在：

```bash
ls ckpts/semantic_full_trivia_train_5000_g10_dense/checkpoint-* | head
```

评估命令：

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_full_trivia_train_5000_g10_dense \
  --checkpoint_type full \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 8
```

查看单个评估进程日志：

```bash
tail -f outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10/shards/shard_0.log
```

同时查看 4 个 shard：

```bash
tail -f outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10/shards/shard_*.log
```

如果评估中断，修复后可用 `--skip_existing` 续跑：

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_full_trivia_train_5000_g10_dense \
  --checkpoint_type full \
  --eval_data outputs/trivia_val_1000_g10_eval_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 8 \
  --skip_existing
```

## 5. 画 Loss 和评估指标曲线

```bash
python scripts/plot_checkpoint_curves.py \
  --metrics_csv outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10/checkpoint_metrics.csv \
  --trainer_state ckpts/semantic_full_trivia_train_5000_g10_dense/trainer_state.json \
  --output_dir outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10/plots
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

## 6. 只保留 Score 最佳 Full Checkpoint

全量 checkpoint 很大。确认 `checkpoint_metrics.csv` 和曲线无误后，可以只保留 `Score` 最高的 checkpoint。

先 dry run，确认将保留和删除哪些目录：

```bash
python scripts/keep_best_checkpoint.py \
  --checkpoint_dir ckpts/semantic_full_trivia_train_5000_g10_dense \
  --metrics_csv outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10/checkpoint_metrics.csv \
  --metric Score
```

确认无误后再真正删除：

```bash
python scripts/keep_best_checkpoint.py \
  --checkpoint_dir ckpts/semantic_full_trivia_train_5000_g10_dense \
  --metrics_csv outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10/checkpoint_metrics.csv \
  --metric Score \
  --delete
```

删除后会保留：

```text
ckpts/semantic_full_trivia_train_5000_g10_dense/checkpoint-{best_step}
```

并写入：

```text
ckpts/semantic_full_trivia_train_5000_g10_dense/keep_best_checkpoint_summary.json
```

## 7. 查看最佳 Checkpoint

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("outputs/checkpoint_eval_semantic_full_trivia_val_1000_g10/checkpoint_metrics.csv")
best = df.sort_values("Score", ascending=False).iloc[0]
print(best[["step", "checkpoint", "Known Acc", "Unknown Acc", "Score", "overall_accuracy", "abstain_rate", "wrong_rate"]])
PY
```

## 8. 关于早停

常见 early stopping 是训练循环内部实现的：每隔 `eval_steps` 暂停训练，切到 eval mode，在验证集上计算指标，然后 callback 判断最近若干次是否没有提升。如果 patience 用完，训练循环自然退出。

对本项目来说，CoKE Score 需要生成答案、字符串匹配并统计 known/unknown 指标，比普通 eval loss 慢很多。第一版建议先训练 10 段、保存 10 个 checkpoint，训练后统一评估 Score 曲线，再决定最佳 checkpoint。
