"""Typeset the English figures at full ACM text width (about 7 inches).

All coordinates remain in the original 1,000-unit viewBox. A label at 18.5
units prints at just over 9 pt even at the smaller 174 mm export width.
"""
import re

FACE = "Arial,Helvetica,Liberation Sans,sans-serif"
# In addition to the original panel/section headings, emphasize elements
# that must be identifiable before tracing a path or reading a scale.
KEYS = {
    "hardware": {"4-entry DTLB", "L1D  ·  8 KiB", "4-bit PHY"},
    "locality": {"Time per load (ns)", "Working set (KiB, log₂)", "Loop time (s)",
                 "Virtual pages in the inner loop", "3 → 4 → 5", "5 → 4 → 3", "2.55"},
    "pressure": {"CRC / pack", "Unpack", "Time since first DMA write request (µs)"},
    "passes": {"16 decoder sweeps", "1 decoder sweep", "Previous ID", "24 decoder layers",
               "LM head", "Next ID"},
    "system": {"Weights", "Activations", "KV cache", "Recovery", "Weight", "prefetch",
               "Resident prefix", "Retry /", "fallback", "Embed", "Attention",
               "Weight prefix", "FP32 KV", "Scratch", "LM head cache"},
    "media": {"Payload (MiB/s)", "CPU time (s)", "Whole rows", "Aligned", "Direct",
              "Forward order", "Reverse order"},
    "datapath": {"Count", "Read slot (KiB)", "Complete row"},
    "lanes": {"Token 0", "Token 1", "Token 2", "Token 3", "Group 0", "Group 2",
              "Group 75", "560 B total · at most two 4 KiB pages"},
    "board": {"Run 1", "Run 2", "TTFT (s)", "Decoder layer", "Prefill time (s)",
              "Token-major", "B6", "Scalar", "Interleaved", "A", "B", "C", "E"},
    "kernel": {"4 scalar calls"},
    "twin": {"Shared activation words"},
    "kv": {"Resident weight rows", "Token 1 · 1 KiB", "Token 0 · 1 KiB"},
    "handoff": {"Weights", "FP32 KV", "Scratch", "LM head cache", "Arena offset (MiB)"},
    "endpoint": {"B6 (first-fill)", "Interleaved prefill", "Normalized to B6 (first-fill)"},
    "integrated": {"Through first token", "After first token", "Prefill batch boundary"},
}


def typeset(key, svg):
    def label(match):
        attrs, text = match.groups()
        weight = int(re.search(r'font-weight="(\d+)"', attrs)[1])
        size = float(re.search(r'font-size="([.\d]+)"', attrs)[1])
        bold = weight >= 550 or text in KEYS[key]
        heading = weight >= 600 and size >= 19.5
        size = max(21.5 if heading else 19.5 if bold else 18.5, size + (1.5 if heading else 1))
        attrs = re.sub(r'font-weight="\d+"', f'font-weight="{700 if bold else 400}"', attrs)
        attrs = re.sub(r'font-size="[.\d]+"', f'font-size="{size:g}"', attrs)
        return f'<text{attrs}>{text}</text>'

    svg = re.sub(r'font-family="[^"]+"', f'font-family="{FACE}"', svg)
    return re.sub(r'<text([^>]+)>(.*?)</text>', label, svg)
