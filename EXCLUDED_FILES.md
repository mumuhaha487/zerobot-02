# 第 1 至 8 轮发布：排除的大文件

下表列出本次发布范围内单个文件超过 15 MB（15,000,000 字节）的全部 16 项，合计 **6,519,097,492 字节**。路径从仓库根目录起算。

| 相对路径 | 字节数 |
| --- | ---: |
| `research/r4_shared/models/Qwen_Qwen3-4B-Q4_K_M.gguf` | 2,497,280,960 |
| `research/r4_shared/models/Qwen_Qwen3-1.7B-Q4_K_M.gguf` | 1,282,439,584 |
| `research/r4_2b4b_cog/results_stage2/anchor135_gpu/conversion/SmolLM2-135M-F32.gguf` | 539,845,120 |
| `research/r4_shared/llama_cuda/cublasLt64_12.dll` | 473,551,360 |
| `research/r4_shared/downloads/cudart-llama-bin-win-cuda-12.4-x64.zip` | 391,443,627 |
| `research/r4_shared/llama_cuda/ggml-cuda.dll` | 388,742,144 |
| `research/astra_bridge_lab/model_cache/SmolLM2-135M/model.safetensors` | 269,060,552 |
| `research/astra_bridge_lab/model_cache/replay_20261203_independent_01/model_cache/SmolLM2-135M/model.safetensors` | 269,060,552 |
| `research/r4_shared/downloads/llama-b6800-bin-win-cuda-12.4-x64.zip` | 176,824,462 |
| `research/r4_shared/llama_cuda/cublas64_12.dll` | 100,033,536 |
| `research/r8b_colab_e2e_crack/transfer/bridge4.zip` | 28,067,245 |
| `research/r4_shared/downloads/source-b6800.zip` | 26,629,213 |
| `research/r8b_colab_e2e_crack/transfer/bridge17.zip` | 22,567,096 |
| `research/r4_2b4b_cog/results_stage2/anchor135_gpu/conversion/vendor/mistral_common/data/tekken_240911.json` | 19,280,963 |
| `research/r6b_colab_diffbridge/transfer/4b-results.zip` | 19,001,199 |
| `research/r6b_colab_diffbridge/transfer/results.zip` | 15,269,879 |

其他模型权重、第三方依赖副本、下载归档、原始云命令回显和会话临时缓存也按 [.gitignore](.gitignore) 排除。复算使用的小型 NPZ 特征、压缩 CSV 轨迹和 JSONL 试次记录保留。
