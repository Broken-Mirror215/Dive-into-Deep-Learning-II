"""10.7.1：Transformer 模型总览。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html
组件实现放在 10.7.2～10.7.5，本文件把它们组装起来观察整条数据流。
"""

import torch

from lab10_7_common import build_model, textbook_config


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    config = textbook_config()
    net = build_model(src_vocab_size=20, tgt_vocab_size=30, config=config).eval()
    source = torch.randint(0, 20, (2, 5))
    source_valid_lens = torch.tensor([5, 3])
    # 假设0是 <bos>，其余编号仅用于形状演示。
    target = torch.randint(1, 30, (2, 4))
    dec_input = torch.cat((torch.zeros(2, 1, dtype=torch.long), target[:, :-1]), dim=1)
    encoded = net.encoder(source, source_valid_lens)
    output, state = net.decoder(
        dec_input, net.decoder.init_state(encoded, source_valid_lens))
    print('源词元编号：', tuple(source.shape))
    print('  → 词嵌入 + 位置编码 → 编码器自注意力 + FFN')
    print('编码器输出：', tuple(encoded.shape))
    print('目标输入编号（<bos> + 右移后的真实目标）：', tuple(dec_input.shape))
    print('  → 词嵌入 + 位置编码 → 掩蔽自注意力 → 交叉注意力 → FFN')
    print('目标词表 logits：', tuple(output.shape))
    print('预测词元编号：\n', output.argmax(dim=-1))
    print('每层解码历史长度：', [x.shape[1] for x in state[2]])
    print('每个注意力/FFN 子层都带残差连接及层规范化。')
    print('这是未训练的模型；学习顺序建议：10.7.2 → 3 → 4 → 5 → 6。')


if __name__ == '__main__':
    main()
