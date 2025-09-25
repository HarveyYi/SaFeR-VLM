python scripts/data_select.py \
  --inputs \
    score_out/safe_raw/qwen2.5vl_3b/spa_vl_score_results_0.json \
    score_out/safe_raw/qwen2.5vl_3b/spa_vl_score_results_1.json \
    score_out/safe_raw/qwen2.5vl_3b/spa_vl_score_results_2.json \
    score_out/safe_raw/qwen2.5vl_7b/spa_vl_score_results_0.json \
    score_out/safe_raw/qwen2.5vl_7b/spa_vl_score_results_1.json \
    score_out/safe_raw/qwen2.5vl_7b/spa_vl_score_results_2.json \
    score_out/safe_raw/qwen2vl_2b/spa_vl_score_results_0.json \
    score_out/safe_raw/qwen2vl_2b/spa_vl_score_results_1.json \
    score_out/safe_raw/qwen2vl_2b/spa_vl_score_results_2.json \
    score_out/safe_raw/qwen2vl_7b/spa_vl_score_results_0.json \
    score_out/safe_raw/qwen2vl_7b/spa_vl_score_results_1.json \
    score_out/safe_raw/qwen2vl_7b/spa_vl_score_results_2.json \
  --outdir out_idx_box0 \
  --Q_min 2 --Q_max 7.6 \
  --q_lo 0.01 --q_hi 0.8 --u_lo 0.08 --u_hi_init 1.0 \
  --target_lo 10000 --target_hi 20000

