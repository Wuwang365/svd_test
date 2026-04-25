source .venv/bin/activate

收集中间激活值

python collect_activations_qwen3.py \
  --hf-model-dir /home/jetson/model_weights/qwen3-4b \
  --out ./outputs_qwen3_4b_gguf/activations_qwen3_4b.npz \
  --device cpu --dtype float32 --max-length 2048 \
  --num-calibration-samples 512

export LLM_WEIGHTS=/home/jetson/model_weights/qwen3-4b-gguf/Qwen3-4B-Q8_0.gguf
export LLM_ACTIVATIONS=/home/jetson/lxc/svd_llm/outputs_qwen3_4b_gguf/activations_qwen3_4b.npz

低秩分解并重建

python svd_llm_decompose_gguf.py \
  --ratio 0.8 \
  --weights-env LLM_WEIGHTS \
  --activations-env LLM_ACTIVATIONS \
  --out-dir ./outputs_qwen3_4b_gguf \
  --reconstruct-qtype f16


启动对话模式
source .venv/bin/activate
export CHAT_MODEL=/home/jetson/lxc/svd_llm/outputs_qwen3_4b_gguf/Qwen3-4B-Q8_0.svd_reconstructed.gguf
python chat_gguf.py --n-ctx 1024 --n-gpu-layers 0


原有模型的对话模式
source .venv/bin/activate
export CHAT_MODEL=/home/jetson/model_weights/qwen3-4b-gguf/Qwen3-4B-Q8_0.gguf
python chat_gguf.py --n-ctx 1024 --n-gpu-layers 0
