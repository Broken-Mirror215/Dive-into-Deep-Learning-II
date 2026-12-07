"""《动手学深度学习》10.4.2：定义 Bahdanau 注意力解码器。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/bahdanau-attention.html
社区：https://discuss.d2l.ai/t/5754
本节只定义解码器并演示形状，不进行训练；编码器复用第 9.7 节的实现。
"""

import torch
from torch import nn
from d2l import torch as d2l


class AttentionDecoder(d2l.Decoder):
    """在普通解码器接口上，增加读取注意力权重的属性。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def attention_weights(self):
        raise NotImplementedError


class Seq2SeqAttentionDecoder(AttentionDecoder):
    """每个解码步重新计算上下文，再与当前词元嵌入一起输入 GRU。"""

    def __init__(self, vocab_size, embed_size, num_hiddens, num_layers=1,
                 dropout=0, **kwargs):
        super().__init__(**kwargs)
        # 本节的编码器、解码器使用相同的隐状态维数 H。
        # 三个 H 分别是键维数、查询维数、加性注意力内部的隐层维数。
        self.attention = d2l.AdditiveAttention(
            num_hiddens, num_hiddens, num_hiddens, dropout)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # 解码必须从左到右；这里使用与教材一致的单向 GRU。
        # GRU 的 dropout 只作用于层间，单层时不启用。
        self.rnn = nn.GRU(
            embed_size + num_hiddens, num_hiddens, num_layers,
            dropout=dropout if num_layers > 1 else 0)
        self.dense = nn.Linear(num_hiddens, vocab_size)
        self._attention_weights = []

    def init_state(self, enc_outputs, enc_valid_lens, *args):
        # B：批量大小，S：源序列长度，T：目标序列长度，H：隐状态维数。
        # outputs：(S, B, H)，所有时间步的“最终层”隐状态，用作键和值。
        # hidden_state：(层数, B, H)，“最终时间步”的所有层隐状态，
        # 用于初始化解码器。两者的“最终”指代不同，不能互换。
        outputs, hidden_state = enc_outputs
        # enc_valid_lens：(B,)，屏蔽源序列的 <pad>；None 表示不屏蔽。
        return outputs.permute(1, 0, 2), hidden_state, enc_valid_lens

    def forward(self, X, state):
        # state 保存编码器输出 (B, S, H)、当前隐状态 (层数, B, H)
        # 和源序列有效长度。预测时要把更新后的 state 传给下一步。
        enc_outputs, hidden_state, enc_valid_lens = state
        # X 是目标词元编号：(B, T) → 嵌入 (B, T, E) → (T, B, E)。
        X = self.embedding(X).permute(1, 0, 2)
        outputs, self._attention_weights = [], []

        for x in X:
            # 取上一个解码步的“最终层”隐状态作为查询。
            # [-1] 取的是层，不是时间步；(B, H) → (B, 1, H)。
            query = hidden_state[-1].unsqueeze(1)
            # 对源序列全部 S 个位置打分并加权求和，context：(B, 1, H)。
            context = self.attention(
                query, enc_outputs, enc_outputs, enc_valid_lens)
            # 必须沿特征维拼接：(B, 1, H) + (B, 1, E) → (B, 1, H+E)。
            rnn_input = torch.cat((context, x.unsqueeze(1)), dim=-1)
            # GRU 默认以时间为第一维，单步输入为 (1, B, H+E)。
            out, hidden_state = self.rnn(
                rnn_input.permute(1, 0, 2), hidden_state)
            outputs.append(out)
            # 每步权重：(B, 1, S)，列表长度为 T；保留的是 dropout 前的权重。
            self._attention_weights.append(self.attention.attention_weights)

        # 合并 T 个单步输出，再映射到词表：(T, B, H) → (T, B, V)。
        outputs = self.dense(torch.cat(outputs, dim=0))
        # 返回 (B, T, V) 的原始分数 logits，不在这里做 softmax。
        return outputs.permute(1, 0, 2), [
            enc_outputs, hidden_state, enc_valid_lens]

    @property
    def attention_weights(self):
        return self._attention_weights


@torch.no_grad()
def main():
    """教材的形状示例，并额外观察有效长度怎样屏蔽注意力。"""
    torch.manual_seed(42)
    encoder = d2l.Seq2SeqEncoder(
        vocab_size=10, embed_size=8, num_hiddens=16, num_layers=2)
    decoder = Seq2SeqAttentionDecoder(
        vocab_size=10, embed_size=8, num_hiddens=16, num_layers=2)
    encoder.eval()
    decoder.eval()
    X = torch.zeros((4, 7), dtype=torch.long)
    enc_outputs = encoder(X)
    state = decoder.init_state(enc_outputs, None)
    output, state = decoder(X, state)

    print('编码器所有时间步的最终层隐状态：', tuple(enc_outputs[0].shape))
    print('编码器最终时间步的所有层隐状态：', tuple(enc_outputs[1].shape))
    print('解码器输出 (B, T, V)：', tuple(output.shape))
    print('state 的元素数：', len(state))
    print('键和值 (B, S, H)：', tuple(state[0].shape))
    print('更新后的隐状态 (层数, B, H)：', tuple(state[1].shape))
    print('注意力权重列表长度：', len(decoder.attention_weights))
    print('每个解码步的注意力权重 (B, 1, S)：',
          tuple(decoder.attention_weights[0].shape))

    # 额外演示：假设 4 个源句子的有效长度分别为 7、5、3、1。
    # 这里用全零编号只检查形状和掩码，不代表真实翻译数据。
    valid_lens = torch.tensor([7, 5, 3, 1])
    state = decoder.init_state(enc_outputs, valid_lens)
    decoder(X, state)
    weights = decoder.attention_weights[0].squeeze(1)
    print('\n各源句子的有效长度：', valid_lens.tolist())
    print('第一个解码步的注意力权重（填充位置应为 0）：\n', weights)
    print('每个样本在源位置上的权重之和：', weights.sum(dim=-1))
    print('以上模型尚未训练，权重只用于观察形状和掩码。')


if __name__ == '__main__':
    main()
