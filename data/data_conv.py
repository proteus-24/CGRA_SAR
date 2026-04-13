from pathlib import Path
import re
import numpy as np
from PIL import Image


def read_mstar_file(fp: Path):
    raw = fp.read_bytes()

    end_tag = b"[EndofPhoenixHeader]"
    idx = raw.find(end_tag)
    if idx < 0:
        raise ValueError(f"Phoenix header end tag not found: {fp}")

    # header 结束位置：tag 所在行末
    line_end = raw.find(b"\n", idx)
    if line_end < 0:
        line_end = idx + len(end_tag)
    data_start = line_end + 1

    header_text = raw[:line_end].decode("ascii", errors="ignore")

    def extract_int(name: str):
        m = re.search(rf"{name}\s*=\s*([0-9]+)", header_text)
        if not m:
            m = re.search(rf"{name}\s*:\s*([0-9]+)", header_text)
        if not m:
            raise ValueError(f"{name} not found in header: {fp}")
        return int(m.group(1))

    rows = extract_int("NumberOfRows")
    cols = extract_int("NumberOfColumns")

    # MSTAR 数据：magnitude block + phase block
    # 这里只取前 rows*cols 个 float32 作为 magnitude
    mag_count = rows * cols
    mag = np.frombuffer(raw, dtype=">f4", count=mag_count, offset=data_start)

    if mag.size != mag_count:
        raise ValueError(
            f"Unexpected data size in {fp}, expect {mag_count} floats, got {mag.size}"
        )

    mag = mag.reshape(rows, cols)
    return header_text, mag


def save_png_from_mag(mag: np.ndarray, out_file: Path, log_scale=True):
    x = mag.astype(np.float32)

    if log_scale:
        x = np.log1p(np.maximum(x, 0))

    x = x - x.min()
    if x.max() > 0:
        x = x / x.max()

    x = (x * 255).clip(0, 255).astype(np.uint8)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x).save(out_file)


def convert_tree(src_root: str, dst_root: str):
    src_root = Path(src_root)
    dst_root = Path(dst_root)

    # 常见 MSTAR 扩展名：.000, .001, .003, .015, .016, .025, .026 ...
    files = [p for p in src_root.rglob("*") if p.is_file() and re.fullmatch(r"\.\d{3}", p.suffix)]

    print(f"Found {len(files)} files")

    for i, fp in enumerate(files, 1):
        try:
            _, mag = read_mstar_file(fp)
            rel = fp.relative_to(src_root)
            out_file = (dst_root / rel).with_suffix(".png")
            save_png_from_mag(mag, out_file, log_scale=True)
            print(f"[{i}/{len(files)}] OK  {fp} -> {out_file}")
        except Exception as e:
            print(f"[{i}/{len(files)}] FAIL {fp}: {e}")


if __name__ == "__main__":
    # 改成你的路径
    convert_tree(
        src_root=r"D:\BUAA\cgra_sar\PythonProject\smart_reproduction\data",
        dst_root=r"D:\BUAA\cgra_sar\PythonProject\smart_reproduction\data_conv"
    )
