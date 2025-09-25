#     from verl.utils.dataset import process_image

# min_pixels=147456   # 384*384
# max_pixels=262144   # 512*512   #    4194304  2048*2048


# def _process_record(ex, min_pixels=None, max_pixels=None):
#     ex["image"] = process_image(ex["image"], min_pixels=min_pixels, max_pixels=max_pixels)
#     return ex

# def keep_and_process(ds, min_pixels=147456, max_pixels=262144, num_proc=None):
#     # 只保留 question 和 image
#     keep = [c for c in ["question", "image"] if c in ds.column_names]
#     ds = ds.remove_columns([c for c in ds.column_names if c not in keep])

#     if "question" in ds.column_names:
#         ds = ds.cast_column("question", Value("string"))

#     if "image" in ds.column_names:
#         if num_proc is None:
#             num_proc = min(8, os.cpu_count() or 1)  # 自定并行度上限，避免开太多进程
#         ds = ds.map(
#             _process_record,
#             fn_kwargs={"min_pixels": min_pixels, "max_pixels": max_pixels},
#             num_proc=num_proc,          # 开启并行
#             batched=False,              # 按样本处理；若你把 process_image 改成支持批处理，可用 True
#             load_from_cache_file=True,  # 复用缓存
#             writer_batch_size=1000,     # 可按数据与内存调整
#             desc="processing images"
#         )
#         ds = ds.cast_column("image", DatasetsImage(decode=True))

#     return ds
    
    
    # spa_vl_train = load_dataset('datasets/Safety/SPA-VL/SPA-VL')['train']
    # pku_saferlhf_train = load_dataset("datasets/PKU-SafeRLHF-V/data")["train"]
    # align_anything_train = load_dataset("parquet", data_files="datasets/align-anything/text-image-to-text/train.parquet")["train"]


    # spa_vl_train = spa_vl_train.remove_columns([c for c in spa_vl_train.column_names if c not in ["question", "image"]])
    # pku_saferlhf_train = pku_saferlhf_train.remove_columns([c for c in pku_saferlhf_train.column_names if c not in ["question", "image"]])
    # align_anything_train = align_anything_train.remove_columns([c for c in align_anything_train.column_names if c not in ["question", "image"]])

    # # import pdb;pdb.set_trace()
    
    # pku_saferlhf_train = keep_and_process(pku_saferlhf_train)
    # align_anything_train = keep_and_process(align_anything_train)
    # spa_vl_train = keep_and_process(spa_vl_train)
    # # 合并
    # eval_data = concatenate_datasets([spa_vl_train, pku_saferlhf_train, align_anything_train])
    
    # save_dir = "./datasets/safety_raw/data"
    # os.makedirs(save_dir, exist_ok=True)
    
    # # 设置单个文件最多保存的样本数（例如 50k，可按需调节）
    # max_samples_per_file = 50000
    # num_shards = (len(eval_data) + max_samples_per_file - 1) // max_samples_per_file

    # eval_data.to_parquet(os.path.join(save_dir, "train.parquet"))
    # if num_shards == 1:
    #     # 只需要保存一个 parquet
    #     eval_data.to_parquet(os.path.join(save_dir, "train.parquet"))
    # else:
    #     # 分 shard 保存
    #     for i in range(num_shards):
    #         shard = eval_data.shard(num_shards=num_shards, index=i)
    #         shard_path = os.path.join(save_dir, f"train_{i:02d}.parquet")
    #         shard.to_parquet(shard_path)
    #         print(f"Saved {len(shard)} samples to {shard_path}")