# semantic_coke

`semantic_coke` 是一个把 CoKE 的数据构造思路与 `semantic_uncertainty` 的语义熵方法结合起来的项目。

核心目标是构造 `known / unknow` 微调数据：

- 低熵且正确：保留原答案（`known`）
- 高熵，或低熵但错误：标成 `Unknow`（`unknow`）
- 中间不确定样本：默认 `discard`，不参与训练

## 为什么用 pkl 而不是 csv

语义熵流程会产生大量嵌套结构，例如：

- 每题 10 次高温采样答案
- 每次采样对应 token 级 log likelihood 列表
- 语义聚类 id（`semantic_ids`）

这些结构用 `csv` 保存会丢信息或需要大量序列化字符串处理，因此默认主存储使用 `pkl`。  
同时项目支持导出一个精简 `csv` 预览，方便快速检查（例如 `q/pred/semantic_entropy/is_correct/trainset/output_text`）。

## 项目结构

```text
semantic_coke/
  semantic_coke/
    confidence.py
    correctness.py
    entropy.py
    generation.py
    labeling.py
    preprocessing.py
    prompts.py
    modeling.py
  scripts/
    generate_signals.py
    import_semantic_run.py
    build_training_data.py
    train.py
    evaluate_model.py
    get_results.py
    inspect_training_data.py
```

## 1. 安装依赖

推荐复用你已经在 `semantic_uncertainty` 使用的 conda 环境：

```bash
conda activate semantic_uncertainty
cd /home/gyzj/project/semantic_coke
pip install -r requirements.txt
```

如果要用 DeepSpeed 训练，再额外确认：

```bash
pip install deepspeed
```

## 2. 生成 signals（低温 1 次 + 高温 10 次 + 语义熵）

### 2.1 从头生成（推荐主流程）

默认可改为 10000 条：

```bash
cd /home/gyzj/project/semantic_coke

python scripts/generate_signals.py \
  --dataset trivia_qa \
  --split validation \
  --num_samples 10000 \
  --model_name Llama-2-7b-chat \
  --num_generations 10 \
  --output outputs/trivia_10000_signals.pkl \
  --csv_output outputs/trivia_10000_signals_preview.csv
```

说明：

- 每题先低温 `temperature=0.1` 生成 1 次 `pred`
- 再高温 `temperature=1.0` 生成 10 次用于聚类与语义熵
- 输出主文件：`signals.pkl`
- 输出可视化预览：`signals_preview.csv`

### 2.2 复用已跑好的 semantic_uncertainty run

```bash
python scripts/import_semantic_run.py \
  --run_dir /home/gyzj/project/semantic_uncertainty/gyzj/uncertainty/wandb/offline-run-20260505_180955-hxh5vt79 \
  --split validation \
  --output outputs/imported_signals.pkl
```

## 3. 打标签并构造训练数据

### 3.1 语义熵策略（默认）

```bash
python scripts/build_training_data.py \
  --signals outputs/trivia_10000_signals.pkl \
  --output outputs/trivia_10000_semantic_train.pkl \
  --labeled_output outputs/trivia_10000_labeled.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy semantic \
  --selection_policy quantile \
  --known_quantile 0.2 \
  --unknown_quantile 0.8 \
  --max_token 250
```

该策略默认实现：

- `known`: 低熵且正确
- `unknown`: 高熵，或低熵但错误
- `discard`: 不参与训练

### 3.2 对比 CoKE 风格 token 概率策略

```bash
python scripts/build_training_data.py \
  --signals outputs/trivia_10000_signals.pkl \
  --output outputs/trivia_10000_token_train.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy token \
  --token_signal_col pred_minprobs
```

### 3.3 全部标签样本参与训练（可选）

```bash
python scripts/build_training_data.py \
  --signals outputs/trivia_10000_signals.pkl \
  --output outputs/trivia_10000_semantic_all_labeled_train.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy semantic \
  --selection_policy all_labeled
```

## 4. 训练（LoRA / 全量参数）

### 4.1 LoRA 微调

```bash
python scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_10000_semantic_train.pkl \
  --output_dir ckpts/semantic_lora \
  --use_lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 3e-5 \
  --max_steps 4000
```

### 4.2 全量参数微调

```bash
python scripts/train.py \
  --model_name_or_path Llama-2-7b-chat \
  --train_data outputs/trivia_10000_semantic_train.pkl \
  --output_dir ckpts/semantic_full \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 3e-5 \
  --max_steps 4000
```

## 5. 评估（CoKE 风格）

```bash
python scripts/evaluate_model.py \
  --base_model Llama-2-7b-chat \
  --eval_data outputs/trivia_10000_labeled.pkl \
  --checkpoint ckpts/semantic_lora \
  --checkpoint_type lora \
  --output outputs/eval_lora.pkl
```

全参模型评估时改为：

```bash
--checkpoint_type full
```

不加 `--checkpoint` 则评估 base model。

## 6. 汇总结果（类似 CoKE get_results）

```bash
python scripts/get_results.py \
  --eval_pkl outputs/eval_lora.pkl
```

输出包含：

- `Known Acc`
- `Unknown Acc`
- `Score`（二者平均）
- 总体准确率、拒答率、错误率

## 7. 快速检查

```bash
python scripts/inspect_training_data.py outputs/trivia_10000_signals.pkl
python scripts/inspect_training_data.py outputs/trivia_10000_semantic_train.pkl
```

## 8. 密集 checkpoint 评估与曲线

如果想观察训练过程中哪个 checkpoint 最好，建议 LoRA 训练时更密集保存 checkpoint，然后训练后统一评估。

推荐第一轮：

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

评估全部 checkpoint。下面的命令会启动 4 个进程，分别绑定到 4 张卡，每个进程只评估一部分 checkpoint，最后合并 `checkpoint_metrics.csv` 和 `checkpoint_metrics.jsonl`：

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_semantic_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16
```

生成曲线图：

```bash
python scripts/plot_checkpoint_curves.py \
  --metrics_csv outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/checkpoint_metrics.csv \
  --trainer_state ckpts/semantic_lora_trivia_train_5000_g10_dense/trainer_state.json \
  --output_dir outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10/plots
```

图里会包含：

- `training_loss.png`
- `known_acc.png`
- `unknown_acc.png`
- `score.png`
- `abstain_rate.png`
- `wrong_rate.png`
- `known_unknown_score_combined.png`：`Known Acc`、`Unknown Acc`、`Score` 三条曲线画在同一张图里

确认结果后，可以只保留每 100 步、best score 和最后一步，其余 checkpoint 删除：

```bash
python scripts/evaluate_checkpoints_multigpu.py \
  --base_model Llama-2-7b-chat \
  --checkpoint_dir ckpts/semantic_lora_trivia_train_5000_g10_dense \
  --eval_data outputs/trivia_val_1000_g10_semantic_labeled.pkl \
  --output_dir outputs/checkpoint_eval_semantic_lora_trivia_val_1000_g10 \
  --gpu_ids 0,1,2,3 \
  --batch_size 16 \
  --skip_existing \
  --keep_every 100 \
  --keep_best_by Score \
  --keep_last \
  --delete_unkept_checkpoints
```

## 备注

- 默认拒答字符串保持 CoKE 习惯：`Unknow`（不是 `Unknown`）。
- 语义熵计算成本较高：每题高温答案之间要做两两语义关系判断。
- 语义熵是“不确定性”而不是“正确性”，所以默认保留正确性门控来避免“低熵但错”被当成 `known`。
