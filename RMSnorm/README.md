# RMSnorm (Khối mHC — DeepSeek-V4-Flash)

Mô hình C chuẩn phần cứng của khối **RMSnorm** theo luồng:

`RAB (BF16) -> Cast to FP32 -> RMSnorm (FP32, norm_eps) -> Element-wise Multiplication với w_norm (WTB, BF16) -> o_nx (BF16) -> RAB`

Dự án hỗ trợ:
- Kiểm chứng bit-accurate với Golden Output trên 5 layer đầu (`layer_00` → `layer_04`, shape `(4, 256, 4096)` = `4,194,304` phần tử/layer) và xuất `out_C.txt`.
- Khảo sát không gian thiết kế (**DSE**) **10 cấu hình Tiling 1-Pass đọc RAB + Line Buffer** đo thực tế SRAM on-chip, FP32 Ops, số lần gọi hàm tính/đọc/ghi và lưu lượng MB DRAM.

---

## 1. Cấu trúc thư mục

```text
RMSnorm/
├── Makefile                    # Biên dịch và chạy run / test / tiling / clean
├── README.md                   # Hướng dẫn sử dụng và tổng hợp kết quả
├── include/
│   ├── config.h                # Hằng số N_TOKEN (256*4), D_MODEL (4096), NORM_EPS (1e-6f)
│   ├── data_type.h             # Kiểu bf16 và chuyển đổi bf16 <-> fp32 (Round-to-Nearest-Even)
│   ├── data_struct.h           # Struct RAB_format, WTB_format, registers_format
│   ├── load.h                  # Load i_x_A (RAB -> reg), w_norm (WTB -> reg)
│   ├── store.h                 # Store o_nx (reg -> RAB)
│   ├── kernel.h                # Hàm rmsnorm() 3 tầng chuẩn sơ đồ khối
│   └── tiling.h                # Struct TileConfig, PerfStats và hàm run_rmsnorm_tiled()
├── source/
│   ├── data_type.c
│   ├── load.c
│   ├── store.c
│   ├── kernel.c
│   └── tiling.c                # Mô phỏng 1-Pass + Line Buffer theo (Ts, Td) và bộ đếm hiệu năng
├── test/
│   └── main.c                  # Chương trình verify golden (1 layer / --all) & DSE (--tiling)
├── tools/
│   └── golden_tools.py         # Kiểm tra golden & trích w_norm.txt từ checkpoint .safetensors
└── golden_RMSnorm/
    ├── layer_00/
    │   ├── attn.hc_pre.y.txt   # Input golden (BF16 hex)
    │   ├── attn.norm.out.txt   # Output golden (BF16 hex)
    │   ├── w_norm.txt          # Trọng số layers.0.attn_norm.weight (4096 giá trị)
    │   └── out_C.txt           # Output sinh ra từ code C
    ├── layer_01/ ...
    └── layer_04/ ...
```

---

## 2. Chuẩn bị trọng số `w_norm.txt` cho từng layer

Mỗi layer trong DeepSeek-V4-Flash có vector trọng số `w_norm` (`layers.<k>.attn_norm.weight`, BF16, shape `[4096]`) riêng nằm ở từng shard của checkpoint 46 file:

- `layer_00` (`layers.0.attn_norm.weight`): `model-00002-of-00046.safetensors`
- `layer_01` (`layers.1.attn_norm.weight`): `model-00003-of-00046.safetensors`
- `layer_02` (`layers.2.attn_norm.weight`): `model-00004-of-00046.safetensors`
- `layer_03` (`layers.3.attn_norm.weight`): `model-00005-of-00046.safetensors`
- `layer_04` (`layers.4.attn_norm.weight`): `model-00006-of-00046.safetensors`

Trích tự động `w_norm.txt` cho 5 layer đầu từ thư mục chứa các shard `.safetensors` (tự động quét đệ quy cả trong từng thư mục `layer_XX/`):

```powershell
py tools/golden_tools.py extract-layers golden_RMSnorm --out-dir golden_RMSnorm --layers 0 1 2 3 4
```

> **Lưu ý tiết kiệm dung lượng:** Sau khi đã sinh đủ `golden_RMSnorm/layer_XX/w_norm.txt` (~56 KB/layer), bạn có thể **xóa toàn bộ file `.safetensors`** (mỗi file ~3.5 GB) vì code C chỉ đọc `w_norm.txt`.

Kiểm tra nhanh các tensor chứa `norm` bên trong một file `.safetensors`:

```powershell
py tools/golden_tools.py weights <file_hoac_thu_muc_safetensors> --grep norm
```

---

## 3. Hướng dẫn biên dịch và chạy bằng Makefile (Windows / PowerShell)

### Bước 1. Kiểm tra công cụ

```powershell
gcc --version
mingw32-make --version
```

### Bước 2. Biên dịch

```powershell
mingw32-make
```

File thực thi được tạo tại `test/app.exe`.

### Bước 3. Các chế độ chạy

- **Chạy mặc định `layer_00`** (ghi output ra `golden_RMSnorm/layer_00/out_C.txt`):
  ```powershell
  mingw32-make run
  ```

- **Chạy một layer cụ thể** (ví dụ `layer_01`, ghi output ra `golden_RMSnorm/layer_01/out_C.txt`):
  ```powershell
  mingw32-make run LAYER=layer_01
  ```

- **Chạy verify toàn bộ các layer trong `golden_RMSnorm/`** (`layer_00` → `layer_04`, mỗi layer tự sinh `<layer>/out_C.txt`):
  ```powershell
  mingw32-make test
  ```

- **Chạy so sánh 10 cấu hình Tiling 1-Pass + Line Buffer (DSE):**
  ```powershell
  mingw32-make tiling
  # Hoặc chọn layer khác:
  mingw32-make tiling LAYER=layer_02
  ```

- **Dọn file biên dịch để build sạch lại từ đầu:**
  ```powershell
  mingw32-make clean
  mingw32-make test
  ```

*(Trên Linux/macOS/Git Bash thay `mingw32-make` bằng `make`.)*

---

## 4. Quy ước đánh giá & Kết quả kiểm chứng

### Điều kiện PASS
- Không có `NaN` hoặc `Inf` (`nonfin == 0`).
- Tỷ lệ phần tử vượt dung sai `|C - G| <= 1e-3 * RMS(G) + 2^-6 * |G|` nhỏ hơn hoặc bằng `1%`.
- `RMSE / RMS(G) <= 1e-2`.
- Dòng kết quả cuối cùng theo quy ước: `TEST <name> PASS mismatches=<M> samples=<N>` (hoặc `FAIL`).

### Kết quả Verify Golden Output (`mingw32-make test`)

| Layer | Số mẫu | Khớp từng bit (Bit-exact) | Mismatch | Kết quả |
|---|---:|---:|---:|---|
| `layer_00` | 4,194,304 | 4,192,705 (99.9619%) | 0 | **PASS** |
| `layer_01` | 4,194,304 | 4,192,411 (99.9549%) | 0 | **PASS** |
| `layer_02` | 4,194,304 | 4,192,602 (99.9594%) | 0 | **PASS** |
| `layer_03` | 4,194,304 | 4,192,445 (99.9557%) | 0 | **PASS** |
| `layer_04` | 4,194,304 | 4,192,618 (99.9598%) | 0 | **PASS** |

```text
TEST rmsnorm_all PASS mismatches=0 samples=20971520
```

### Kết quả Khảo sát Tiling 1-Pass + Line Buffer (`mingw32-make tiling`, `layer_00`: `1024 x 4096`)

| Cấu hình | SRAM (KB) | FP32 Ops | Compute Calls | DMA Read | DMA Write | DRAM Đọc (MB) | DRAM Ghi (MB) | Tổng DRAM (MB) | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1P_Ts1_Td64` | 24.0 | 16,781,312 | 132,096 | 1,025 | 1,024 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |
| `1P_Ts1_Td128` | 24.0 | 16,781,312 | 66,560 | 1,025 | 1,024 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |
| **`1P_Ts1_Td256`** | **24.0** | 16,781,312 | 33,792 | 1,025 | 1,024 | 8.0078 | 8.0000 | 16.0078 | **PASS (mm=0)** |
| `1P_Ts1_Td512` | 24.0 | 16,781,312 | 17,408 | 1,025 | 1,024 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |
| `1P_Ts1_Td4096` | 24.0 | 16,781,312 | 1,024 | 1,025 | 1,024 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |
| `1P_Ts4_Td256` | 72.0 | 16,781,312 | 33,792 | 257 | 256 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |
| **`1P_Ts16_Td256`** | **264.0** | 16,781,312 | 33,792 | 65 | 64 | 8.0078 | 8.0000 | 16.0078 | **PASS (mm=0)** |
| `1P_Ts16_Td512` | 264.0 | 16,781,312 | 17,408 | 65 | 64 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |
| `1P_Ts64_Td256` | 1,032.0 | 16,781,312 | 33,792 | 17 | 16 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |
| `1P_Ts64_Td4096` | 1,032.0 | 16,781,312 | 16 | 17 | 16 | 8.0078 | 8.0000 | 16.0078 | PASS (mm=0) |

```text
TEST rmsnorm_tiling_dse PASS mismatches=0 samples=41943040
```
