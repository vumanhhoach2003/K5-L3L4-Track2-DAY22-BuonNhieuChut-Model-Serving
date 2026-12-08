# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: BuonNhieuChut - 1 người: Vũ Mạnh Hoạch · Máy: i5-12450HX, Ram 12GB, GPU: NVIDIA RTX 3050 6GB Laptop · Engine + phiên bản: llama.cpp b13070 (CUDA 12.4)
Model: Qwen3-1.7B (Q4_K_M, Q8_0) · Ngày đo: 2026-12-08

## Khuyến nghị

Trên máy laptop RTX 3050 6 GB (12 GB RAM), khuyến nghị chạy **`llama.cpp` b13070 (CUDA 12.4)** với bản quant **`Qwen3-1.7B-Q4_K_M.gguf`** và **`-np 2`** slot (kèm bố cục prompt A để giữ prefix cache). Cấu hình này **qua toàn bộ gate** (`mean KLD = 0.0184`, `same-top = 90.6%`, `VN = 21/30`, chỉ giảm 3.3 điểm % so với `Q8_0`), decode đạt `123.7 ± 0.2 t/s`, và đạt knee **`3.529 req/s`** (`goodput max = 2.641 req/s`, `p95 TTFT = 1.38 s`, `ITL p50 = 13–14 ms`) dưới SLO `TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms`.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-1.7B-Q4_K_M.gguf` | `results/quant.json` |
| Số slot (-np) | `2` | `results/sweep.json` |
| Knee dưới SLO (req/s) | `3.529` (`goodput max 2.641 req/s`) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức chuẩn cho attention đầy đủ (GQA/MHA): `bytes/token = 2 (K và V) × num_hidden_layers × num_key_value_heads × head_dim × bytes_per_element`.
- **Qwen3-0.6B / Qwen3-1.7B** (28 layers, 8 kv_heads, head_dim 128): `114.688 B/token` (`448.00 MiB` ở `-c 4096` với `f16`; `238.00 MiB` với `q8_0`).
- **Qwen3-4B / Qwen3-8B** (36 layers, 8 kv_heads, head_dim 128): `147.456 B/token` (`576.00 MiB` ở `-c 4096` với `f16`).
- **Qwen3-14B** (40 layers, 8 kv_heads, head_dim 128): `163.840 B/token` (`640.00 MiB` ở `-c 4096` với `f16`).
- **Đối chiếu với `llama-server` (`Qwen3-1.7B-Q4_K_M`, `-c 4096`, `-np 1`):**
  - `f16`: công thức `448.00 MiB` · server `448.0 MiB` · lệch **+0.00%**.
  - `q8_0`: công thức `238.00 MiB` (`34/32` byte/phần tử) · server `238.0 MiB` · lệch **+0.00%**.
  - Hai con số khớp tuyệt đối vì `Qwen3-1.7B` dùng full attention thuần (không phải hybrid hay MLA) và không có overhead ngoài block KV ở cấu hình này.

## 2 · Thứ tự prompt

- **Dự đoán trước khi đo:** Bố cục A đặt khối cố định (system + 18 tools) ở đầu nên từ lượt 2 sẽ tái sử dụng toàn bộ prefix cache (~3.000 token), giúp TTFT giảm mạnh. Bố cục B đặt giờ ở đầu làm token đầu tiên thay đổi mỗi lượt nên không tái sử dụng được prefix cache (`cache_n ≈ 0`, `B·reuse 0` chậm). Kỳ vọng `--cache-reuse 256` sẽ phát hiện phần trùng phía sau và cứu được B.
- **Kết quả đo (20 lượt/biến thể trên `Qwen3-1.7B-Q4_K_M`):**
  - `A·reuse 0`: TTFT trung vị **24 ms**, `prompt_n` trung vị **42**, `cache_n` trung vị **2990**.
  - `B·reuse 0`: TTFT trung vị **725 ms**, `prompt_n` trung vị **3018**, `cache_n` trung vị **14**.
  - `B·reuse 256`: TTFT trung vị **690 ms**, `prompt_n` trung vị **3018**, `cache_n` trung vị **14**.
- **Nhận xét:** Kết quả **khác một nửa so với dự đoán**: `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn chỉ đạt 14 token trước vị trí giờ thay đổi, TTFT vẫn cao gấp ~29× so với A). Nguyên nhân là cơ chế `--cache-reuse` trong `llama.cpp` chỉ bỏ qua đoạn token cũ bị cắt trong cache chứ không bỏ qua token mới chèn ở đầu prompt, nên chỉ một token thay đổi ở đầu đã chặn toàn bộ phần khớp phía sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld <= 0.05`, `min_same_top_pct >= 90%`, `max_vi_drop_pts <= 5` điểm — chấp nhận sai lệch phân phối nhỏ và điểm tiếng Việt giảm tối đa 5 điểm để đổi lấy tốc độ decode cao hơn.

| Model | Kích thước | `tg128` (t/s) | `pp512` (t/s) | Mean KLD | Same-top % | Tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_K_M.gguf` | 1.03 GiB | `123.7 ± 0.2` | `5526` | `0.0184` | `90.6%` | `21/30` (70.0%) | **QUA** |
| `Qwen3-1.7B-Q8_0.gguf` | 1.71 GiB | `80.6 ± 0.1` | `5838` | `0.0019` | `97.4%` | `22/30` (73.3%) | **QUA** |

- **Pha được tăng tốc vs không tăng tốc:** Quant `Q4_K_M` tăng tốc rõ rệt pha **decode (`tg128`)** gấp ~1.53× (`123.7` so với `80.6 t/s`) do decode bị nghẽn băng thông bộ nhớ (memory-bandwidth bound). Ngược lại, pha **prefill (`pp512`)** bị nghẽn tính toán (compute-bound) nên `Q4_K_M` không nhanh hơn `Q8_0` (`5526` vs `5838 t/s`).
- Cả hai bản đều qua gate; `Q4_K_M` được chọn vì vượt qua tất cả ngưỡng chất lượng trong khi decode nhanh hơn 53% và tiết kiệm VRAM cho KV cache khi tăng `-np`.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson trên `Qwen3-1.7B-Q4_K_M.gguf` với SLO `TTFT p95 <= 2.0 s`, `ITL <= 100 ms`:
- **`-np 1`:** knee = **3.529 req/s** (`p95 TTFT = 1.78 s`, `goodput max = 2.530 req/s`, `ITL p50 = 11 ms`). Tại `4.235 req/s`, `p95 TTFT` vọt lên `2.50 s` và hàng chờ dài ra.
- **`-np 2`:** knee = **3.529 req/s** (`p95 TTFT = 1.38 s`, `goodput max = 2.641 req/s`, `ITL p50 = 13–14 ms`). Đây là cấu hình cho `goodput` cao nhất và `p95 TTFT` tốt hơn `-np 1` ở cùng mức tải knee.
- **`-np 4`:** knee giảm xuống **2.823 req/s** (`p95 TTFT = 1.69 s`, `goodput max = 2.286 req/s`, `ITL p50 = 14–19 ms`). Tại `3.529 req/s`, dù `p95 TTFT = 1.92 s` nhưng hàng chờ bắt đầu dài ra nên không được tính là knee.
- **Đánh đổi khi thêm slot:** Tăng `-np` từ 1 lên 2 và 4 làm `ITL p50` lúc tải nhẹ/vừa tăng dần từ `11 ms` lên `13–14 ms` rồi `14–19 ms` do nhiều slot cạnh tranh băng thông GPU và chia nhỏ dung lượng/bước decode; `-np 4` vừa chậm hơn mỗi token vừa có `knee` thấp hơn `-np 2`.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề (`1.7B` thay vì `8B`):** Do máy có 12 GB RAM và GPU 6 GB VRAM (bản `Qwen3-8B-Q8_0` 8,7 GB sẽ gây tràn RAM/swap), nhóm đo trên `Qwen3-1.7B` (`--tier 8gb`) và tự tính base logits KLD từ `Qwen3-1.7B-BF16.gguf`. Số tuyệt đối về tốc độ và knee không áp dụng trực tiếp cho `8B`.
- **Tập đo nhỏ & tổng hợp:** KLD chỉ đo trên 8 chunk × 512 token, task tiếng Việt chỉ gồm 30 câu synthetic của LogiX-VN; có thể chưa phản ánh hết các lỗi ở context dài (chưa chạy Cửa 2 needle-in-a-haystack).
- **Môi trường laptop:** Đo trên Windows 11 với các tác vụ nền bình thường và tản nhiệt laptop (có thể thermal throttle nhẹ khi chạy dài); bước sweep mặc định dùng 20 request mỗi mức rate và output cố định 32 token (`ignore_eos`).
