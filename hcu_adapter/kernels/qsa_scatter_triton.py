import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_scatter_rows_vec_kernel(
    buf_ptr,
    loc_ptr,
    val_ptr,
    ROW_ELEMS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dst = tl.load(loc_ptr + row).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = cols < ROW_ELEMS
    v = tl.load(val_ptr + row * ROW_ELEMS + cols, mask=mask)
    tl.store(buf_ptr + dst * ROW_ELEMS + cols, v, mask=mask)


def scatter_rows(buffer, loc, values):
    loc = loc.long().reshape(-1)
    n_rows = loc.numel()
    if n_rows != values.shape[0]:
        raise ValueError("QSA scatter row count mismatch")
    if not buffer.is_contiguous():
        raise ValueError("QSA scatter destination must be contiguous")
    if not n_rows:
        return
    if not buffer.shape[0] or buffer.numel() // buffer.shape[0] != values.numel() // n_rows:
        raise ValueError("QSA scatter destination size mismatch")
    if not values.numel():
        return
    loc = loc.clamp(0, max(buffer.shape[0] - 1, 0))
    values = values.to(buffer.dtype).contiguous()
    if buffer.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        buffer = buffer.view(torch.uint8)
        values = values.view(torch.uint8)
    row_elems = values.numel() // n_rows
    # Tile wide rows to bound the per-program register footprint.
    block_cols = min(triton.next_power_of_2(row_elems), 4096)
    num_warps = 2 if block_cols <= 128 else (4 if block_cols <= 512 else 8)
    grid = (n_rows, triton.cdiv(row_elems, block_cols))
    _qsa_scatter_rows_vec_kernel[grid](
        buffer.view(-1), loc, values.view(-1),
        ROW_ELEMS=row_elems, BLOCK_COLS=block_cols, num_warps=num_warps,
    )
