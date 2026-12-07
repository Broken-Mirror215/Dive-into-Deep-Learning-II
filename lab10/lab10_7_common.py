"""10.7 各小节共用的文件加载、位置编码和模型配置。

位置编码沿用 10.6.3 的正弦/余弦公式，并支持逐词预测的位置偏移。
教材：https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html
"""

import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch import nn
from d2l import torch as d2l


LAB_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = LAB_DIR.parent / 'data' / 'transformer-10.7.6'


def load_lab(filename):
    """按路径导入含点号的章节文件；缓存模块，且不运行该文件的 main。"""
    path = LAB_DIR / filename
    name = '_d2l_' + path.stem.replace('.', '_')
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


class PositionalEncoding(nn.Module):
    """为序列各位置添加不同的正弦/余弦向量；P 不参与梯度更新。"""

    def __init__(self, num_hiddens, dropout, max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        positions = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1)
        scales = torch.exp(torch.arange(0, num_hiddens, 2, dtype=torch.float32)
                           * (-math.log(10000.0) / num_hiddens))
        angles = positions * scales
        P = torch.zeros(1, max_len, num_hiddens)
        P[:, :, 0::2] = torch.sin(angles)
        P[:, :, 1::2] = torch.cos(angles[:, :num_hiddens // 2])
        # buffer 随模型移动设备；可按公式重建，不必写入模型文件。
        self.register_buffer('P', P, persistent=False)

    def forward(self, X, offset=0):
        end = offset + X.shape[1]
        if offset < 0 or end > self.P.shape[1]:
            raise ValueError('序列位置超出位置编码范围')
        # 逐词推理时，offset 为已解码长度，不能每次都取位置0。
        return self.dropout(X + self.P[:, offset:end].to(dtype=X.dtype))


def textbook_config(num_layers=2):
    """10.7.6 的模型结构参数。"""
    return dict(key_size=32, query_size=32, value_size=32, num_hiddens=32,
                norm_shape=[32], ffn_num_input=32, ffn_num_hiddens=64,
                num_heads=4, num_layers=num_layers, dropout=0.1)


def build_model(src_vocab_size, tgt_vocab_size, config):
    """从结构配置组装编码器和解码器，训练及恢复模型共用此函数。"""
    encoder_cls = load_lab('lab10.7.4.py').TransformerEncoder
    decoder_cls = load_lab('lab10.7.5.py').TransformerDecoder
    encoder = encoder_cls(src_vocab_size, **config)
    decoder = decoder_cls(tgt_vocab_size, **config)
    return d2l.EncoderDecoder(encoder, decoder)
