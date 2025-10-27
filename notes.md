## KBLaM 操作与运维笔记

统一导航：
- 1. 代码更新（Gitee 仓库）
- 2. 跑代码指令（单卡/8卡/Stage3/后台）
- 3. 查看日志与进度（位置/命令）
- 4. 数据规模估算与去重（45k 计算/合并）
- 5. 并行 FAQ（8 卡常见问题）

---

## 1) 代码更新（Gitee 仓库）

远程仓库：`https://gitee.com/ivan6666/kbla-m.git`

情形一：本地有改动，需要保留（安全更新）

```bash
cd ~/projects/kbla-m   # 切到你的仓库目录
# KBLaM 生成数据运行说明（NPU 环境）
git stash push -m "my-local-changes-$(date +%F_%H-%M-%S)"
git fetch origin
git pull origin master
git stash pop

若出现冲突：
```bash
# 解决冲突后：
git add <冲突文件>
git commit -m "merge conflict resolved"
```

```bash
cd ~/projects/kbla-m
git fetch origin
git reset --hard origin/master
```
建议：日常跑实验的服务器用“无改动版”；需要调代码时用“有改动版”。

---

## 2) 跑代码指令（单卡/8卡/Stage3/后台）

以下命令均在仓库根目录执行（包含 dataset_generation 子目录）。

### 2.1 本地服务器（单卡）

```bash
python dataset_generation/gen_synthetic_data.py \
  --model_name "/data/models/Meta-Llama-3.1-8B-Instruct" \
  --endpoint_url hf-local \
  --max_per_data_type 2 \
  --epochs 1 \
  --names_per_instruction 3 \
  --retry_on_dup 6 \
  --temperature 0.9 --top_p 0.9 \
  --num_shards 1 --shard_id 0 \
  --dedup_key json \
  --disable_stage3 \
  --seed 1000 \
  --allow_unicode
```

说明：用于小规模烟测，验证 dup 下降与英文输出稳定。

### 2.2 公司服务器（单卡）


```bash
python dataset_generation/gen_synthetic_data.py \
  --model_name "/home/wf16333_linux/data/models/Meta-Llama-3.1-8B-Instruct" \
  --endpoint_url hf-local \
  --max_per_data_type 2 \
  --epochs 1 \
  --names_per_instruction 3 \
  --retry_on_dup 6 \
  --temperature 0.9 --top_p 0.9 \
  --json_temperature 0.7 \
  --num_shards 1 --shard_id 0 \
  --dedup_key json \
  --max_repeats_per_name 3 \
  --disable_stage3 \
  --seed 1001 \
  --no_fsync_seen \
  --seen_flush_every 100
```
#### 验证命令：
```bash
BASE="datasets/synthetic_data/$(ls -1t datasets/synthetic_data | head -n1)"
RAW=$(cat "$BASE/shards/shard-0/synthetic_data_raw.json" | wc -l)
echo "RAW_ENTS = $RAW"
tail -n 20 "$BASE/shards/shard-0/synthetic_data_raw.json" | jq -r '.name'
grep '"status":' "logs/dataset_generation_logs/$(ls -1t logs/dataset_generation_logs | head -n1)/progress.jsonl" | sort | uniq -c
```

### 2.3 公司服务器（8 卡并行，目标 ≈45k RAW）
参数建议（稳妥方案）：`max_per_data_type=42, epochs=2, names_per_instruction=12, retry_on_dup=8, temperature=0.9, top_p=0.9, dedup_key=json, allow_unicode, max_repeats_per_name=3`。

```bash
set -e
RUN_ID="$(date +%F_T%H-%M-%S)"
RUN_ROOT="$(pwd)/logs/dataset_generation_logs"
for i in $(seq 0 7); do
  SEED=$((1000 + i))
  nohup python dataset_generation/gen_synthetic_data.py \
    --model_name "/home/wf16333_linux/data/models/Meta-Llama-3.1-8B-Instruct" \
    --endpoint_url hf-local \
    --max_per_data_type 42 \
    --epochs 2 \
    --names_per_instruction 12 \
    --retry_on_dup 8 \
    --temperature 0.9 --top_p 0.9 \
    --json_temperature 0.7 \
    --num_shards 8 --shard_id $i \
    --dedup_key json \
    --max_repeats_per_name 3 \
    --run_root "$RUN_ROOT" \
    --run_id "$RUN_ID" \
    --seed $SEED \
    --no_fsync_seen \
    --seen_flush_every 200 \
    --disable_stage3 \
    > shard_$i.out 2>&1 &
done
wait
echo "All shards finished."
```
#### 监控命令
```bash
BASE="datasets/synthetic_data/$RUN_ID"
RAW=$(find "$BASE" -name synthetic_data_raw.json -print0 | xargs -0 cat | wc -l)
QA=$(find "$BASE" -name synthetic_data_QA.json -print0 | xargs -0 cat | wc -l)
echo "RAW_ENTS = $RAW"
echo "QA_PAIRS = $QA"
tail -n 100 "$BASE/shards/shard-0/synthetic_data_raw.json" | jq -r '.name'
grep '"status":' "logs/dataset_generation_logs/$RUN_ID/progress.jsonl" | sort | uniq -c
```
备注：每卡一个进程；如需更大规模可适当提高 `names_per_instruction` 或 `epochs`。

2.4 只跑 Stage3（对现有 QA 做名称扰动/问答扩展）

处理一个 run 的所有分片（公司服务器路径示例）：

```bash
RUN_ID="2025-08-26T10-00-00"
python dataset_generation/stage3_only.py \
  --model_name "/home/wf16333_linux/data/models/Meta-Llama-3.1-8B-Instruct" \
  --endpoint_url hf-local \
  --qa_glob "datasets/synthetic_data/${RUN_ID}/shards/*/synthetic_data_QA.json" \
  --temperature 0.7 --top_p 0.9 --max_tokens 256 \
  --run_root "logs/dataset_generation_logs" \
  --run_id "${RUN_ID}_stage3"
```

只做名称扰动（公司服务器路径示例）：

```bash
python dataset_generation/stage3_only.py \
  --model_name "/home/wf16333_linux/data/models/Meta-Llama-3.1-8B-Instruct" \
  --endpoint_url hf-local \
  --qa_glob "datasets/synthetic_data/${RUN_ID}/shards/*/synthetic_data_QA.json" \
  --disable_augment
```

只做问答扩展（公司服务器路径示例）：

```bash
python dataset_generation/stage3_only.py \
  --model_name "/home/wf16333_linux/data/models/Meta-Llama-3.1-8B-Instruct" \
  --endpoint_url hf-local \
  --qa_glob "datasets/synthetic_data/${RUN_ID}/shards/*/synthetic_data_QA.json" \
  --disable_perturb
```

2.4 后台运行与会话
- 你现在的 `nohup ... &` 就是后台：Ctrl+C 不会杀进程；断开 SSH 也不影响（SIGHUP 忽略）。
- 更可控：tmux/screen 保存历史、掉线可重连。

```bash
tmux new -s kblam
# 在 tmux 里执行 for 循环；断线后：
tmux attach -t kblam
```

---

## 3) 查看日志与进度（位置/命令）

日志文件说明（目录：`logs/dataset_generation_logs/<run_id>/`）
- run.log：汇总；logs/shard-*.log：分片；cfg.json：参数快照。
- progress.jsonl：结构化进度；errors.jsonl：结构化错误；heartbeat.jsonl：心跳。
- latest：指向最近一次 run 的软链接（快捷入口）。

数据产出：`datasets/synthetic_data/<run_id>/shards/<shard-*>/`

常用查看顺序（从项目根）：

```bash
cd /root/KBLaM
# 1) 找到本次运行目录（latest 软链）
readlink -f logs/dataset_generation_logs/latest
ls -lh logs/dataset_generation_logs/latest
ls -lh logs/dataset_generation_logs/latest/logs

# 2) 实时跟随日志（汇总 + 分片）
tail -F -n 200 logs/dataset_generation_logs/latest/logs/run.log
tail -F -n 100 logs/dataset_generation_logs/latest/logs/shard-*.log

tail -n 50 logs/dataset_generation_logs/latest/progress.jsonl
tail -n 50 logs/dataset_generation_logs/latest/errors.jsonl

RUN_ID="$(basename "$(readlink -f logs/dataset_generation_logs/latest)")"
ls -lh datasets/synthetic_data/${RUN_ID}/shards/shard-0 || true
```

```bash
tail -n 100 logs/run.log && tail -n 20 errors.jsonl
tail -F logs/shard-0.log   # 多开终端并行跟分片
```

### 3.1 汇总脚本：按分片统计本次生成规模（表格输出）

脚本：`scripts/summarize_synthetic_run.sh`
- 用法（默认统计 latest 对应的 RUN）：

```bash
bash scripts/summarize_synthetic_run.sh
```

- 指定 RUN_ID：

```bash
bash scripts/summarize_synthetic_run.sh 2025-08-26_T16-31-56
```

输出列解释（按列）：
- SHARD：分片名（shard-0…shard-N）。
- RAW_ENTS：实体原始条数＝该分片 `synthetic_data_raw.json` 的行数；每行 1 个实体（含 name/description/objectives/purpose）。
- QA_PAIRS：已落盘的问答条数＝该分片 `synthetic_data_QA.json` 的行数；文件不存在时显示 “-”（说明尚未产出第 2 阶段数据）。
- EST_QA：预估问答条数＝RAW_ENTS × 3（每个实体会生成 3 条 QA：description/objectives/purpose）。在没有 `synthetic_data_QA.json` 时可作粗估。
- PROG_IDX：进度索引＝目录下 `progress*.json` 的 `instruction_index` 值（从 0 开始），表示该分片已处理到的指令编号；达到该分片指令总数时表示完成。

TOTAL 行会汇总 RAW_ENTS，并在存在 `synthetic_data_QA.json` 时汇总 QA_PAIRS；否则仅给出 EST_QA 的总计。

---

## 4) 数据规模估算与去重

45k 估算与参数：
- 总 QA ≈ 指令数 × names_per_instruction × 3
- 指令数 = min(max_per_data_type, 48) × 60
- 接近 45k 的两套：
  - 稍高：`--max_per_data_type 42 --names_per_instruction 6` → 45,360
  - 稍低：`--max_per_data_type 41 --names_per_instruction 6` → 44,280

统计当前 RUN 的 QA 行数：

```bash
RUN_ID=YOUR_RUN_ID
find datasets/synthetic_data/$RUN_ID/shards -name 'synthetic_data_QA.json' -exec wc -l {} + | awk '{s+=$1} END {print s}'
```

合并多个 RUN 并按 (name, description_type, description) 去重（需 jq）：

```bash
jq -s '. | add' \
  <(cat datasets/synthetic_data/RUN_A/shards/*/synthetic_data_QA.json) \
  <(cat datasets/synthetic_data/RUN_B/shards/*/synthetic_data_QA.json) \
| jq -c 'unique_by([.name,.description_type,.description])' \
> merged_deduped_QA.json
```

---

## 5) 并行 FAQ（8 卡常见问题）

1) 是否每卡一个进程？
- 是，每卡一个独立 Python 进程，对应不同 --shard_id。

2) 8 个进程 vs 1 个 8 卡进程？
- 是 8 个并行进程，不是 1 个进程吃 8 卡。

3) 日志分开还是一起？
- 两者都有：`run.log/progress/errors/heartbeat` 汇总；`logs/shard-*.log` 分片。

4) 数据会重复吗？
- 分片切分避免结构性重复；内容可能语义相似，合并后建议去重。

5) 如何得到约 45k QA？
- 见上文“数据规模估算与去重”。

6) 后台运行、断线影响？
- `nohup ... &` 后台；Ctrl+C 不影响；断线不影响。更推荐 tmux。

7) 不想一次跑完怎么分批？
- 续跑保持 run_id 和切分参数不变；或分批跑部分分片；或新建 run_id 分阶段扩量后合并。

---

## 附：快速质检命令（原始 RAW 合并后）

```bash
# 1) 同名高频检查（是否出现极端高频名）
jq -r '.name' all_raw.jsonl | tr '[:upper:]' '[:lower:]' \
  | sort | uniq -c | sort -nr | head -30

# 2) 高频模板词（母题）
jq -r '[.description,.objectives,.purpose]|join(" ")' all_raw.jsonl \
  | tr '[:upper:]' '[:lower:]' \
  | grep -oE 'artisanal bakery|vibrant street art|family-owned|non-profit organization' \
  | sort | uniq -c | sort -nr | head

# 3) 字段长度粗分布
jq -r '.description' all_raw.jsonl | awk '{print length}' \
  | awk '{sum+=$1; n+=1} END{print "desc_avg_len=",sum/n}'
```
