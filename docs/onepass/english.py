"""English labels for the report. All measured values come from samples.py."""
import re

NAV = ("Hardware", "Inference", "Architecture", "Weight I/O", "Prefill", "RV32 kernels",
       "Attention & KV", "Workspace", "Decoding", "B0–B6", "FlexInfer", "Results")

# Translate whole cells so that a new label cannot silently change an archived value.
CELLS = {
    "主机构建": "Host build", "前五名": "Top five", "词表校验": "Checksum",
    "校验差异所在步": "Steps with checksum differences", "无": "None",
    "策略": "Policy", "阶段": "Phase", "总访问行": "Rows read", "异常": "Failures",
    "头部异常": "In head", "头部 / 百万": "Head / million", "其余 / 百万": "Rest / million",
    "预填充": "Prefill", "解码": "Decode", "模型": "Model", "同步次数": "Sync calls",
    "预取次数": "Prefetch calls", "同步 MiB": "Sync MiB", "预取 MiB": "Prefetch MiB",
    "申请锁定 MiB": "Lock request (MiB)", "Qwen 兼容版": "Qwen (adapted)",
    "实现": "Implementation", "首词延迟 (s)": "TTFT (s)", "24 层 (s)": "24 layers (s)",
    "分片等待 (s)": "Tile wait (s)", "总延迟 (s)": "Total (s)", "设备读取 (MiB)": "Device reads (MiB)",
    "D · 未入选": "D · Excluded", "内核 D": "Kernel D", "次序": "Order",
    "896 维 (s)": "Dim. 896 (s)", "4,864 维 (s)": "Dim. 4,864 (s)", "加权降幅": "Weighted reduction",
    "整行": "Whole rows", "仅调整行数": "Row count only", "每段 5 组": "5 groups per block",
    "正序": "Forward", "反序": "Reverse", "内核 I · 行宽": "Input width",
    "单行四路 (s)": "Single row (s)", "双行四路 (s)": "Dual row (s)", "耗时降幅": "Time saved",
    "KV 布局": "KV layout", "解码 (s)": "Decode (s)", "峰值 RSS (MiB)": "Peak RSS (MiB)",
    "E₁ · 逐位置": "E₁ · Per position", "E₂ · 逐位置": "E₂ · Per position", "F · 2 KiB 位置对": "F · 2 KiB pairs",
    "输入": "Prompt", "候选": "Candidates", "块覆盖率": "Blocks touched",
    "前 64 名召回率": "Top-64 recall", "概率质量": "Mass", "一致前缀": "Prefix match",
    "长台账": "Ledger", "观测日记": "Observation log", "逐头 256": "Per head, 256",
    "逐头 128": "Per head, 128", "共享 256": "Shared, 256",
    "存储方案": "KV precision", "矩阵读取 (MiB)": "Matrix reads (MiB)",
    "平均 KL": "Mean KL", "首选一致": "Top-1 matches", "整段一致": "Sequences",
    "全 FP32": "All FP32", "仅 K": "Keys only", "仅 V": "Values only", "前 12 层": "First 12 layers",
    "后 12 层": "Last 12 layers", "低 KL 的 24 项": "24 lowest KL", "高 KL 的 24 项": "24 highest KL",
    "全 BF16": "All BF16", "B · 输入优先": "B · Token-Major", "E · 量化组交错": "E · Group-Interleaved",
    "解码 1 (s)": "Step 1 (s)", "解码 2 (s)": "Step 2 (s)", "标定轮": "Calibration",
    "版本": "Variant", "实测 (s)": "Actual (s)", "线性 (s)": "Linear (s)", "线性误差": "Linear error",
    "修正 (s)": "Adjusted (s)", "修正误差": "Adjusted error", "I/O 或点积": "I/O or kernel",
    "轮次": "Run", "读取 CPU (s)": "Reader CPU (s)", "请求": "Requests", "重试": "Retries",
    "回退": "Fallbacks", "无计数": "Unavailable", "G · 整行缓冲": "G · Whole rows",
    "G · 对齐缓冲": "G · Aligned", "G · 直接 I/O": "G · Direct I/O",
    "H · 逐字节": "H · Bytewise", "H · 32 位打包": "H · Packed 32-bit",
    "输入 / 输出": "Input / output", "槽 0": "Slot 0", "槽 1": "Slot 1",
    "Up 首个分片后半区": "First Up tile, latter half", "完整 OnePass": "Full OnePass",
    "次数": "Runs", "解码 (s/token)": "Decode (s/token)",
    "B2 双槽": "B2 two slots", "B3 分块预装": "B3 chunked preload", "B3 批宽 4": "B3 width 4",
    "B3 批宽 8": "B3 width 8", "B4 固定": "B4 fixed", "B6 共享": "B6 shared", "B6 限额": "B6 capped",
    "指标": "Metric", "B0 · 内存映射": "B0 · mmap", "相对 B0": "Change vs. B0",
    "端到端延迟 (s)": "End-to-end latency (s)", "单步解码 (s)": "One decode step (s)",
    "逻辑矩阵访问 (MiB)": "Logical matrix reads (MiB)", "吞吐 (请求/h)": "Throughput (requests/h)",
    "读取效率 (请求/GiB)": "Read efficiency (requests/GiB)",
}
for mode in ("G · 直接 I/O", "H · 逐字节", "H · 32 位打包"):
    for run in (" 1", " 2"):
        CELLS[mode + run] = CELLS[mode] + run
for policy in ("B3", "B4", "B6"):
    CELLS[policy + " 首次遍历驻留"] = policy + " First-Fill"
    CELLS[policy + " 预装"] = policy + " preload"


def cell(text):
    value = CELLS.get(text, text).replace("、", ", ")
    if re.search(r"[\u3400-\u9fff]", value):
        raise ValueError("Untranslated report cell: " + text)
    return value


def table(md):
    return re.sub(r"(?<=\| )[^|\n]+?(?= \|)", lambda m: cell(m[0]), md)
