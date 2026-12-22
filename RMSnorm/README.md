# RMSnorm (khối mHC — DeepSeek-V4-Flash)

Mô hình C của khối RMSnorm theo luồng:
`RAB (BF16) -> Cast to FP32 -> RMSnorm (FP32, norm_eps) -> Element-wise Multiplication với w_norm (WTB, BF16) -> o_nx (BF16) -> RAB`.

## 1. Cấu trúc thư mục

```text
RMSnorm/
├── Makefile
├── README.md
├── include/
│   ├── config.h           # Hằng số N_TOKEN (256*4), D_MODEL (4096), NORM_EPS (1e-6f)
│   ├── data_type.h        # Kiểu bf16 và chuyển đổi bf16 <-> fp32
│   ├── data_struct.h      # Struct RAB_format, WTB_format, registers_format
│   ├── load.h             # Load i_x_A (RAB -> reg), w_norm (WTB -> reg)
│   ├── store.h            # Store o_nx (reg -> RAB)
│   └── kernel.h           # Hàm rmsnorm()
├── source/
│   ├── data_type.c
│   ├── load.c
│   ├── store.c
│   └── kernel.c
├── test/
│   └── main.c             # Chương trình verify với golden và ghi out_C.txt
├── tools/
│   └── golden_tools.py    # Công cụ kiểm tra golden và trích w_norm.txt từ checkpoint .safetensors
└── golden_RMSnorm/
    ├── layer_00/
    │   ├── attn.hc_pre.y.txt   # Input golden (BF16 hex)
    │   ├── attn.norm.out.txt   # Output golden (BF16 hex)
    │   ├── w_norm.txt          # Trọng số input_layernorm.weight của layer_00
    │   └── out_C.txt           # Output sinh ra từ code C (sau khi chạy)
    ├── layer_01/ ...
    └── layer_04/ ...
```

## 2. Chuẩn bị trọng số `w_norm.txt` cho từng layer

Mỗi layer có bộ trọng số `w_norm` (`layers.<k>.attn_norm.weight`, BF16, shape `[4096]`) nằm ở từng shard riêng trong checkpoint 46 file của DeepSeek-V4-Flash:
- `layer_00` (`layers.0.attn_norm.weight`): `model-00002-of-00046.safetensors`
- `layer_01` (`layers.1.attn_norm.weight`): `model-00003-of-00046.safetensors`
- `layer_02` (`layers.2.attn_norm.weight`): `model-00004-of-00046.safetensors`
- `layer_03` (`layers.3.attn_norm.weight`): `model-00005-of-00046.safetensors`
- `layer_04` (`layers.4.attn_norm.weight`): `model-00006-of-00046.safetensors`

Trích tự động `w_norm.txt` cho 5 layer đầu (`layer_00` đến `layer_04`) từ thư mục chứa các shard `.safetensors` (tự động quét đệ quy cả trong từng thư mục `layer_XX/`):

```powershell
py tools/golden_tools.py extract-layers golden_RMSnorm --out-dir golden_RMSnorm --layers 0 1 2 3 4
```

> **Lưu ý tiết kiệm dung lượng:** Sau khi đã sinh đủ file `golden_RMSnorm/layer_XX/w_norm.txt` (~56 KB/layer), bạn có thể **xóa toàn bộ file `.safetensors`** (mỗi file ~3.5 GB) vì code C chỉ đọc `w_norm.txt`.

Nếu muốn kiểm tra tên tensor bên trong một file `.safetensors`:

```powershell
py tools/golden_tools.py weights <file_hoac_thu_muc_safetensors> --grep norm
```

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

File thực thi sẽ được tạo tại `test/app.exe`.

### Bước 3. Chạy verify

- **Chạy mặc định `layer_00`** (ghi output ra `golden_RMSnorm/layer_00/out_C.txt`):
  ```powershell
  mingw32-make run
  ```

- **Chạy một layer cụ thể** (ví dụ `layer_01`, ghi output ra `golden_RMSnorm/layer_01/out_C.txt`):
  ```powershell
  mingw32-make run LAYER=layer_01
  ```

- **Chạy toàn bộ các layer có trong `golden_RMSnorm/`** (`layer_00`..`layer_04`, mỗi layer tự sinh `<layer>/out_C.txt`):
  ```powershell
  mingw32-make test
  ```

- **Chạy so sánh 7 phương án Tiling (DSE — đo thực tế SRAM, FP32 Ops, số lần gọi tính/đọc/ghi, MB DRAM và verify golden):**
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

## 4. Quy ước kết quả đầu ra

Mỗi lần chạy sẽ ghi file `out_C.txt` (mỗi dòng 1 giá trị BF16 hex 4 chữ số) vào thư mục layer tương ứng và in dòng kết quả cuối cùng theo quy ước:

```text
TEST layer_00_attn.norm.out PASS mismatches=0 samples=4194304
```

Điều kiện `PASS`: không có `NaN/Inf`, tỷ lệ phần tử vượt dung sai (`atol = 1e-3 * RMS(G)`, `rtol = 2^-6`) ≤ 1%, và `RMSE/RMS <= 1e-2`.
