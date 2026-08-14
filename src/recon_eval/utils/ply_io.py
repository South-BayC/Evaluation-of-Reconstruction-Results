"""PLY 点云文件读写（支持 ASCII / binary_little_endian / binary_big_endian）"""
from typing import Tuple, List, Dict
import numpy as np

# PLY 标准属性类型 → numpy dtype 名称映射
_PLY_TYPE_MAP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def _parse_header(f) -> Tuple[str, int, List[str], Dict[str, int], int]:
    """解析 PLY 头部。
    返回: (fmt, vertex_count, prop_types, prop_index, header_end_offset)
    - fmt: 'ascii' | 'binary_little_endian' | 'binary_big_endian'
    - prop_types: 每个属性的 numpy dtype 名（按声明顺序）
    - prop_index: 属性名 → 列索引
    - header_end_offset: 头部结束的字节偏移（含 end_header 行之后的换行符）
    """
    fmt = None
    vertex_count = 0
    prop_types = []
    prop_index = {}
    header_end_offset = 0
    while True:
        line = f.readline()
        if not line:
            raise ValueError("PLY 头部不完整，未找到 end_header")
        header_end_offset += len(line)
        stripped = line.decode("ascii", errors="replace").strip()
        parts = stripped.split()
        if not parts:
            continue
        if parts[0] == "format":
            if len(parts) < 3:
                raise ValueError(f"format 行格式错误: {stripped}")
            fmt = parts[1]
        elif parts[0] == "element" and parts[1] == "vertex":
            vertex_count = int(parts[2])
        elif parts[0] == "element":
            # 其他元素（face 等）：跳过其属性定义，本程序不需要
            pass
        elif parts[0] == "property":
            if len(parts) == 3:
                # 标量属性: property <type> <name>
                dtype_name = _PLY_TYPE_MAP.get(parts[1])
                if dtype_name is None:
                    raise ValueError(f"不支持的属性类型: {parts[1]}")
                prop_types.append(dtype_name)
                prop_index[parts[2]] = len(prop_types) - 1
            # len(parts) == 5 的列表属性（property list ...）本程序忽略
        elif stripped == "end_header":
            break
    if fmt is None:
        raise ValueError("未找到 format 声明")
    if vertex_count <= 0:
        raise ValueError("未找到有效的 element vertex 声明")
    return fmt, vertex_count, prop_types, prop_index, header_end_offset


def load_ply(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载 PLY 点云文件，支持 ASCII / binary_little_endian / binary_big_endian。
    按属性名（x/y/z/intensity）定位数据列，不依赖列顺序或列数。

    Returns:
        points: (N, 3) float64 坐标
        intensities: (N,) float64 强度（属性缺失时全为 1.0）
    Raises:
        FileNotFoundError / ValueError
    """
    with open(filepath, "rb") as f:
        fmt, vertex_count, prop_types, prop_index, header_end_offset = _parse_header(f)

        x_idx = prop_index.get("x")
        y_idx = prop_index.get("y")
        z_idx = prop_index.get("z")
        int_idx = prop_index.get("intensity")
        if x_idx is None or y_idx is None or z_idx is None:
            raise ValueError("PLY 缺少 x/y/z 坐标属性")

        points = np.zeros((vertex_count, 3), dtype=np.float64)
        intensities = np.full(vertex_count, 1.0, dtype=np.float64)

        if fmt == "ascii":
            # ASCII：按属性顺序逐行解析
            for i in range(vertex_count):
                line = f.readline()
                if not line:
                    raise ValueError(f"顶点数据不足，期望 {vertex_count} 个，读到 {i} 个")
                parts = line.decode("ascii", errors="replace").split()
                if len(parts) < len(prop_types):
                    raise ValueError(f"顶点行字段数不足: {line}")
                points[i, 0] = float(parts[x_idx])
                points[i, 1] = float(parts[y_idx])
                points[i, 2] = float(parts[z_idx])
                if int_idx is not None:
                    intensities[i] = float(parts[int_idx])
        elif fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            # 构造结构化 dtype
            dtype_list = [(f"prop_{j}", endian + t) for j, t in enumerate(prop_types)]
            dt = np.dtype(dtype_list)
            raw = f.read(vertex_count * dt.itemsize)
            if len(raw) < vertex_count * dt.itemsize:
                raise ValueError(f"顶点数据不完整")
            data = np.frombuffer(raw, dtype=dt, count=vertex_count)
            points[:, 0] = data[f"prop_{x_idx}"]
            points[:, 1] = data[f"prop_{y_idx}"]
            points[:, 2] = data[f"prop_{z_idx}"]
            if int_idx is not None:
                intensities[:] = data[f"prop_{int_idx}"]
        else:
            raise ValueError(f"不支持的 PLY 格式: {fmt}")

    if vertex_count == 0:
        raise ValueError(f"未能从文件中解析出点云数据: {filepath}")
    return points, intensities