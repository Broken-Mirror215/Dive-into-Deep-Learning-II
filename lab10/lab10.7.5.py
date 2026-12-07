"""10.7.5：Transformer 解码器。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html
每层：带因果掩码的自注意力 → 编码器－解码器注意力 → FFN。
训练并行处理目标序列，预测则通过 state 保存各层已有的输入表示。
"""

import math

import torch
from torch import nn
from d2l import torch as d2l

from lab10_7_common import PositionalEncoding, load_lab


MultiHeadAttention = load_lab('lab10.5.2.py').MultiHeadAttention
PositionWiseFFN = load_lab('lab10.7.2.py').PositionWiseFFN
AddNorm = load_lab('lab10.7.3.py').AddNorm


class DecoderBlock(nn.Module):
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
                 dropout, i, **kwargs):
        super().__init__(**kwargs)
        self.i = i
        self.attention1 = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.attention2 = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        self.addnorm2 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens, num_hiddens)
        self.addnorm3 = AddNorm(norm_shape, dropout)

    def forward(self, X, state):
        enc_outputs, enc_valid_lens, cache = state
        # 缓存的是本层自注意力的输入表示，不是已经投影后的 K/V。
        # 教材这种简单缓存仍会重新投影历史表示。
        previous = cache[self.i]
        past_len = 0 if previous is None else previous.shape[1]
        key_values = X if previous is None else torch.cat((previous, X), dim=1)
        cache[self.i] = key_values

        # 第 t 个查询只能看到此前及当前的位置，禁止使用未来目标词元。
        # 整段训练时各行为 [1,2,...,T]；有历史缓存时加 past_len。
        # eval 时也保留掩码，支持整段评估和多词元分块预测。
        batch_size, num_steps, _ = X.shape
        dec_valid_lens = (past_len + torch.arange(
            1, num_steps + 1, device=X.device)).repeat(batch_size, 1)
        X2 = self.attention1(X, key_values, key_values, dec_valid_lens)
        Y = self.addnorm1(X, X2)

        # 交叉注意力：Q 来自解码器，K/V 来自编码器的全部输出。
        # enc_valid_lens 屏蔽源句子的 <pad>，不限制源端未来位置。
        Y2 = self.attention2(Y, enc_outputs, enc_outputs, enc_valid_lens)
        Z = self.addnorm2(Y, Y2)
        return self.addnorm3(Z, self.ffn(Z)), state


class TransformerDecoder(d2l.AttentionDecoder):
    def __init__(self, vocab_size, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,
                 num_heads, num_layers, dropout, **kwargs):
        super().__init__(**kwargs)
        self.num_hiddens = num_hiddens
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, num_hiddens)
        self.pos_encoding = PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module(f'block{i}', DecoderBlock(
                key_size, query_size, value_size, num_hiddens, norm_shape,
                ffn_num_input, ffn_num_hiddens, num_heads, dropout, i))
        self.dense = nn.Linear(num_hiddens, vocab_size)
        self._attention_weights = [[], []]

    def init_state(self, enc_outputs, enc_valid_lens, *args):
        # 每个新句子或新训练批次都创建新状态，不能复用上一句的缓存。
        return [enc_outputs, enc_valid_lens, [None] * self.num_layers]

    def forward(self, X, state):
        # 各层缓存长度一致；用第0层缓存长度确定当前词元的绝对位置。
        first_cache = state[2][0]
        offset = 0 if first_cache is None else first_cache.shape[1]
        X = self.pos_encoding(
            self.embedding(X) * math.sqrt(self.num_hiddens), offset=offset)
        self._attention_weights = [[], []]
        for block in self.blks:
            X, state = block(X, state)
            self._attention_weights[0].append(block.attention1.attention.attention_weights)
            self._attention_weights[1].append(block.attention2.attention.attention_weights)
        # 返回 (B, T, vocab_size) 的 logits，不在这里使用 softmax。
        return self.dense(X), state

    @property
    def attention_weights(self):
        # [自注意力/交叉注意力][层] → (B*h, 当前查询数, 键数)。
        return self._attention_weights


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    block = DecoderBlock(24, 24, 24, 24, [24], 24, 48, 8, 0, 0).eval()
    X, valid_lens = torch.randn(2, 4, 24), torch.tensor([3, 2])
    output, _ = block(X, [torch.randn(2, 5, 24), valid_lens, [None]])
    print('单层 DecoderBlock 输出：', tuple(output.shape))
    print('样本0、头0的因果注意力矩阵：\n',
          block.attention1.attention.attention_weights[0])
    print('每行只关注当前位置及之前的位置；右上三角为0。')

    decoder = TransformerDecoder(
        200, 24, 24, 24, 24, [24], 24, 48, 8, 2, 0).eval()
    memory = torch.randn(2, 5, 24)
    tokens = torch.randint(0, 200, (2, 4))
    full, _ = decoder(tokens, decoder.init_state(memory, valid_lens))
    state, pieces = decoder.init_state(memory, valid_lens), []
    for token in tokens.split(1, dim=1):
        logits, state = decoder(token, state)
        pieces.append(logits)
    print('整段解码输出：', tuple(full.shape))
    print('逐词解码后各层缓存形状：', [tuple(x.shape) for x in state[2]])
    print('整段与逐词解码的最大误差：',
          (full - torch.cat(pieces, dim=1)).abs().max().item())


if __name__ == '__main__':
    main()
