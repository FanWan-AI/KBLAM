### 验证llm-api可用
 python src/kblam/models/llm_available.py --provider qwen


### 小规模测试使用qwen-plus来生成合成数据
python dataset_generation/gen_synthetic_data.py \
  --model_name qwen-plus \
  --endpoint_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api_key "$DASHSCOPE_API_KEY" \
  --max_per_data_type 1 \
  --names_per_instruction 1 \
  --epochs 1 \
  --disable_stage3


  ### 生成5k数据的代码
export RUN_ID=synthetic-5k-$(date +%s)
python dataset_generation/gen_synthetic_data.py \
  --model_name qwen-plus \
  --endpoint_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api_key "$DASHSCOPE_API_KEY" \
  --run_id "$RUN_ID" \
  --max_per_data_type 12 \
  --names_per_instruction 4 \
  --epochs 2 \
  --retry_on_dup 2 \
  --seen_flush_every 200 \
  --progress_every 100 \
  --heartbeat_every 50 \
  --disable_stage3