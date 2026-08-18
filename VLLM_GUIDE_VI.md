# Chạy Qwen3-Reranker-0.6B bằng vLLM

Đây là checkpoint reranker gốc `Qwen/Qwen3-Reranker-0.6B`, không phải embedding
model. Nó nhận một query cùng các documents và trả relevance score để sắp xếp
lại kết quả retrieval.

## Thông số đã xác minh

- Kiến trúc gốc: `Qwen3ForCausalLM`.
- 595.776.512 tham số BF16.
- Weight: 1.191.588.280 byte.
- SHA-256: `27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b`.
- Context model: 32K; setup mặc định dùng 8.192 token cho GPU 8 GB.
- Token class: `no=2152`, `yes=9693`.
- Smoke test RTX 4060: passage đúng `0.996406`, passage sai `0.000005`.

## Vì sao cần cấu hình đặc biệt

Checkpoint gốc dự đoán token `no` và `yes` như một causal language model. Để dùng
vLLM Score/Rerank API hiệu quả, phải chuyển cách nạp sang
`Qwen3ForSequenceClassification` bằng:

```json
{
  "architectures": ["Qwen3ForSequenceClassification"],
  "classifier_from_token": ["no", "yes"],
  "is_original_qwen3_reranker": true
}
```

Đồng thời phải truyền `qwen3_reranker.jinja`. Nếu thiếu override hoặc template,
server có thể vẫn khởi động nhưng score/ranking không đúng.

## 1. Yêu cầu

- Linux hoặc WSL2; vLLM không hỗ trợ Windows native.
- NVIDIA GPU compute capability 7.5 trở lên.
- NVIDIA driver nhìn thấy trong WSL/Linux qua `nvidia-smi`.
- Conda/Miniconda và Git LFS.

RTX 4060 8 GB chạy được bản BF16 0.6B mà không cần quantization.

## 2. Clone model

```bash
git lfs install
git clone https://github.com/tucuong2308/Qwen3-Reranker-0.6B.git
cd Qwen3-Reranker-0.6B
git lfs pull
ls -lh model.safetensors
```

Nếu weight chỉ khoảng 130 byte, đó là Git LFS pointer; chạy lại `git lfs pull`.

## 3. Chuẩn bị Conda `llm`

```bash
conda create -n llm python=3.12 -y
conda activate llm
python -m pip install -U pip
python -m pip install -U vllm
```

Kiểm tra:

```bash
vllm --version
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 4. Khởi động

```bash
chmod +x run-vllm.sh
./run-vllm.sh
```

Script tương đương:

```bash
vllm serve . \
  --runner pooling \
  --served-model-name qwen3-reranker-0.6b \
  --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' \
  --chat-template ./qwen3_reranker.jinja \
  --dtype auto \
  --gpu-memory-utilization 0.80 \
  --max-model-len 8192 \
  --enable-prefix-caching \
  --host 127.0.0.1 \
  --port 8001
```

## 5. Test `/v1/rerank`

```bash
python test-rerank.py
```

Hoặc:

```bash
curl http://127.0.0.1:8001/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-reranker-0.6b",
    "query": "Thủ đô của Việt Nam là gì?",
    "documents": [
      "Python là một ngôn ngữ lập trình.",
      "Hà Nội là thủ đô của Việt Nam."
    ],
    "top_n": 2
  }'
```

Response chứa `results` đã xếp hạng, mỗi phần tử có `index` và
`relevance_score`.

## 6. Test `/score`

`/score` phù hợp khi chấm các cặp query-document song song:

```bash
curl http://127.0.0.1:8001/score \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-reranker-0.6b",
    "queries": ["Thủ đô của Việt Nam là gì?"],
    "documents": ["Hà Nội là thủ đô của Việt Nam."]
  }'
```

## 7. Tùy chỉnh

```bash
PORT=9000 \
MAX_MODEL_LEN=4096 \
GPU_MEMORY_UTILIZATION=0.75 \
MAX_NUM_SEQS=8 \
./run-vllm.sh
```

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `CONDA_ENV` | `llm` | Môi trường Conda |
| `MODEL_DIR` | thư mục repo | Thư mục model |
| `SERVED_MODEL_NAME` | `qwen3-reranker-0.6b` | Tên API |
| `HOST` | `127.0.0.1` | Địa chỉ listen |
| `PORT` | `8001` | Cổng server |
| `GPU_MEMORY_UTILIZATION` | `0.80` | Tỷ lệ VRAM vLLM dùng |
| `MAX_MODEL_LEN` | `8192` | Context tối đa |
| `MAX_NUM_SEQS` | `16` | Số sequence mỗi scheduler batch |

Tham số bổ sung được chuyển thẳng cho vLLM:

```bash
HOST=0.0.0.0 ./run-vllm.sh --api-key "your-secret-key"
```

## 8. Xử lý lỗi

### CUDA out of memory

```bash
MAX_MODEL_LEN=4096 GPU_MEMORY_UTILIZATION=0.70 MAX_NUM_SEQS=4 ./run-vllm.sh
```

### Score không hợp lý

Kiểm tra log khởi động phải có runner pooling và conversion sang sequence
classification. Không bỏ `--hf-overrides` hoặc `--chat-template`. Không thay
`qwen3_reranker.jinja` bằng chat template sinh văn bản mặc định của model.

### Clone thiếu weight

```bash
git lfs install
git lfs pull
ls -lh model.safetensors tokenizer.json
```

### Serve từ `/mnt/c` hoặc `/mnt/d` chậm

Copy/clone repo vào filesystem Linux, ví dụ
`$HOME/models/Qwen3-Reranker-0.6B`.
