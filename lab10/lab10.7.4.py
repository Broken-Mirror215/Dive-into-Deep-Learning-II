"""10.7.4：Transformer 编码器。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html
词嵌入 + 位置编码 → 多层 EncoderBlock，每层包含自注意力和 FFN。
"""

import math

import torch
from torch import nn
from d2l import torch as d2l

from lab10_7_common import PositionalEncoding, load_lab


MultiHeadAttention = load_lab('lab10.5.2.py').MultiHeadAttention
PositionWiseFFN = load_lab('lab10.7.2.py').PositionWiseFFN
AddNorm = load_lab('lab10.7.3.py').AddNorm


class EncoderBlock(nn.Module):
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
                 dropout, use_bias=False, **kwargs):
        super().__init__(**kwargs)
        self.attention = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads,
            dropout, bias=use_bias)
        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens, num_hiddens)
        self.addnorm2 = AddNorm(norm_shape, dropout)

    def forward(self, X, valid_lens):
        # Q、K、V 来自同一层的输入；源端有效长度屏蔽填充键。
        # 两个子层及残差连接都保持 (B, S, H)。
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        return self.addnorm2(Y, self.ffn(Y))


class TransformerEncoder(d2l.Encoder):
    def __init__(self, vocab_size, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,
                 num_heads, num_layers, dropout, use_bias=False, **kwargs):
        super().__init__(**kwargs)
        self.num_hiddens = num_hiddens
        self.num_heads = num_heads
        self.embedding = nn.Embedding(vocab_size, num_hiddens)
        self.pos_encoding = PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module(f'block{i}', EncoderBlock(
                key_size, query_size, value_size, num_hiddens, norm_shape,
                ffn_num_input, ffn_num_hiddens, num_heads, dropout, use_bias))
        self.attention_weights = []

    def forward(self, X, valid_lens, *args):
        # 词元编号 (B, S) → 嵌入 (B, S, H)，缩放后加入位置编码。
        X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens))
        self.attention_weights = []
        for block in self.blks:
            X = block(X, valid_lens)
            # 每层权重 (B*h, S, S)，用于观察不同位置之间的联系。
            self.attention_weights.append(block.attention.attention.attention_weights)
        return X  # (B, S, H)，每个源位置保留一个表示。


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # 教材使用 H=24、8个头，每个头3维。
    block = EncoderBlock(24, 24, 24, 24, [24], 24, 48, 8, 0.5).eval()
    X, valid_lens = torch.ones((2, 100, 24)), torch.tensor([3, 2])
    print('单层 EncoderBlock 输出：', tuple(block(X, valid_lens).shape))
    encoder = TransformerEncoder(
        200, 24, 24, 24, 24, [24], 24, 48, 8, 2, 0.5).eval()
    output = encoder(torch.ones((2, 100), dtype=torch.long), valid_lens)
    print('两层 TransformerEncoder 输出：', tuple(output.shape))
    print('每层注意力权重形状：', [tuple(w.shape) for w in encoder.attention_weights])
    print('编码器可同时参考全部有效源位置；valid_lens 只屏蔽填充键。')


if __name__ == '__main__':
    main()
