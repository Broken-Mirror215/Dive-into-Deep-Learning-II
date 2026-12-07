"""《动手学深度学习》10.4.3：训练带 Bahdanau 注意力的 seq2seq。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/bahdanau-attention.html
复用 10.4.2 的注意力解码器，完成训练、示例翻译和注意力可视化。
默认训练 250 轮；快速检查：python lab10.4.3.py --epochs 3
结果保存在项目 data/seq2seq-attention-10.4.3 中，不依赖启动目录。
"""

import argparse
import csv
import json
import runpy
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # 保存图片，适用于终端及 PyCharm。
import matplotlib.pyplot as plt
import torch
from torch import nn
from d2l import torch as d2l


DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
OUTPUT_DIR = DATA_DIR / 'seq2seq-attention-10.4.3'

# 文件名包含点号，不能直接用普通 import；run_path 读取其中的类定义。
# 10.4.2 的 main 受 __name__ 保护，这里不会执行它的演示。
Seq2SeqAttentionDecoder = runpy.run_path(
    str(Path(__file__).with_name('lab10.4.2.py'))
)['Seq2SeqAttentionDecoder']


def load_data_nmt(batch_size, num_steps, num_examples=600):
    """沿用 9.5、9.7 节的数据处理，复用项目内已经下载的英法数据集。"""
    d2l.DATA_HUB['fra-eng'] = (
        'https://d2l-data.s3-accelerate.amazonaws.com/fra-eng.zip',
        '94646ad1522d915e7b0f9296181140edcf86a4f5',
    )
    archive_path = d2l.download('fra-eng', cache_dir=str(DATA_DIR))
    with zipfile.ZipFile(archive_path) as archive:
        text = d2l.preprocess_nmt(
            archive.read('fra-eng/fra.txt').decode('utf-8'))
    source, target = [], []
    for line in text.splitlines():
        if len(source) >= num_examples:
            break
        pair = line.split('\t')
        if len(pair) != 2:
            continue
        src, tgt = pair[0].split(), pair[1].split()
        if src and tgt:
            source.append(src)
            target.append(tgt)
    if not source:
        raise ValueError('没有可用的英法句子对')
    reserved = ['<pad>', '<bos>', '<eos>']
    src_vocab = d2l.Vocab(source, min_freq=2, reserved_tokens=reserved)
    tgt_vocab = d2l.Vocab(target, min_freq=2, reserved_tokens=reserved)
    src_array, src_valid_len = d2l.build_array_nmt(source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = d2l.build_array_nmt(target, tgt_vocab, num_steps)
    data_iter = d2l.load_array(
        (src_array, src_valid_len, tgt_array, tgt_valid_len), batch_size)
    return data_iter, src_vocab, tgt_vocab


def train_seq2seq(net, data_iter, lr, num_epochs, tgt_vocab, device):
    """沿用教材训练算法，以终端进度和损失记录替代 Notebook 动画。"""
    def xavier_init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
        elif isinstance(module, nn.GRU):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)

    # 同时初始化编码器、解码器和加性注意力中的线性层。
    net.apply(xavier_init_weights)
    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss = d2l.MaskedSoftmaxCELoss()
    net.train()
    history = []
    for epoch in range(num_epochs):
        start = time.perf_counter()
        loss_sum, token_count = 0.0, 0
        for batch in data_iter:
            optimizer.zero_grad()
            X, X_valid_len, Y, Y_valid_len = [x.to(device) for x in batch]
            # 强制教学：输入 [<bos>, y1, y2, ...]，标签 [y1, y2, ..., <eos>]。
            # 源端 X_valid_len 屏蔽注意力的填充位置；
            # 目标端 Y_valid_len 屏蔽损失的填充位置，两种掩码作用不同。
            bos = torch.full((Y.shape[0], 1), tgt_vocab['<bos>'],
                             dtype=Y.dtype, device=device)
            dec_input = torch.cat((bos, Y[:, :-1]), dim=1)
            Y_hat, _ = net(X, dec_input, X_valid_len)
            # Y_hat：(B, T, V)；l：(B,)，每个样本一个带掩码损失。
            l = loss(Y_hat, Y, Y_valid_len)
            l.sum().backward()
            d2l.grad_clipping(net, 1)
            optimizer.step()
            loss_sum += l.sum().item()
            token_count += Y_valid_len.sum().item()

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        # 与教材的打印口径一致：l 已按全部 T 个位置平均，再除有效词元数。
        # 因此该数值不是通常所说的“逐词元平均交叉熵”。
        epoch_loss = loss_sum / token_count
        history.append(dict(epoch=epoch + 1, loss=epoch_loss,
                            tokens_per_sec=token_count / elapsed))
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == num_epochs:
            print(f'epoch {epoch + 1:3d}/{num_epochs}: loss {epoch_loss:.4f}, '
                  f'{token_count / elapsed:.1f} tokens/sec on {device}',
                  flush=True)
    return history


def save_training_results(net, src_vocab, tgt_vocab, history, config, output_dir):
    """保存权重、结构配置和词表，后续预测须使用同样的注意力模型。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_type='bahdanau-attention',
                    model_state_dict=net.state_dict(), config=config,
                    src_idx_to_token=src_vocab.idx_to_token,
                    tgt_idx_to_token=tgt_vocab.idx_to_token),
               output_dir / 'model.pt')
    with (output_dir / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'loss', 'tokens_per_sec'])
        writer.writeheader()
        writer.writerows(history)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row['epoch'] for row in history], [row['loss'] for row in history])
    ax.set(xlabel='epoch', ylabel='loss (textbook metric)',
           title='Bahdanau attention: section 10.4.3')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / 'loss.png', dpi=150)
    plt.close(fig)


@torch.no_grad()
def translate_examples(net, src_vocab, tgt_vocab, num_steps, device, output_dir):
    """按教材进行贪心翻译，画出最后一个例句的注意力权重。"""
    examples = [('go .', 'va !'), ('i lost .', "j'ai perdu ."),
                ("he's calm .", 'il est calme .'),
                ("i'm home .", 'je suis chez moi .')]
    results = []
    for english, french in examples:
        translation, attention_seq = d2l.predict_seq2seq(
            net, english, src_vocab, tgt_vocab, num_steps, device,
            save_attention_weights=True)
        # 未训练充分时可能立即生成 <eos> 或只生成一个词元。
        # 这种情况没有二元词组可匹配，记为 0，避免旧版 d2l.bleu 除零。
        score = (d2l.bleu(translation, french, k=2)
                 if len(translation.split()) >= 2 else 0.0)
        print(f'{english} => {translation or "<empty>"}, BLEU-2 {score:.3f}')
        results.append(dict(source=english, reference=french,
                            translation=translation, bleu=score))
    print('这些是教材演示句子的分数，不是独立测试集上的泛化评估。')
    with (output_dir / 'translations.json').open('w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # attention_seq 是“预测步 → 解码器权重列表 → (B, 1, S)”。
    # 贪心预测时每次只解码一步，故 step[0][0, 0] 取出该步的 S 个权重。
    source_tokens = (examples[-1][0].split() + ['<eos>'])[:num_steps]
    weights = torch.stack([step[0][0, 0] for step in attention_seq]).cpu()
    weights = weights[:, :len(source_tokens)]  # 保留源端 <eos>，去掉 <pad>。
    target_tokens = results[-1]['translation'].split()
    # d2l 保存了预测 <eos> 那一步的权重，但翻译字符串不包含 <eos>。
    if len(attention_seq) > len(target_tokens):
        target_tokens.append('<eos>')
    fig, ax = plt.subplots(figsize=(6, 4))
    pcm = ax.imshow(weights.numpy(), cmap='Reds', aspect='auto', vmin=0)
    ax.set(xticks=range(len(source_tokens)), xticklabels=source_tokens,
           yticks=range(len(target_tokens)), yticklabels=target_tokens,
           xlabel='Source tokens (keys)', ylabel='Predicted tokens (queries)',
           title=f'Attention: {examples[-1][0]}')
    fig.colorbar(pcm, ax=ax, label='Weight')
    fig.tight_layout()
    fig.savefig(output_dir / 'attention.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='10.4.3：训练 Bahdanau 注意力模型')
    parser.add_argument('--epochs', type=int, default=250, help='训练轮数，教材为 250')
    parser.add_argument('--num-examples', type=int, default=600, help='训练句子对数量')
    parser.add_argument('--threads', type=int, default=1, help='PyTorch CPU 线程数')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if min(args.epochs, args.num_examples, args.threads) <= 0:
        parser.error('epochs、num-examples 和 threads 必须为正整数')
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    embed_size, num_hiddens, num_layers, dropout = 32, 32, 2, 0.1
    batch_size, num_steps, lr = 64, 10, 0.005
    device = d2l.try_gpu()
    train_iter, src_vocab, tgt_vocab = load_data_nmt(
        batch_size, num_steps, args.num_examples)
    print(f'设备：{device}；训练轮数：{args.epochs}；'
          f'样本数：{len(train_iter.dataset)}；'
          f'英文/法文词表大小：{len(src_vocab)}/{len(tgt_vocab)}', flush=True)
    # 训练步骤和 9.7.4 相同，主要变化是用 10.4.2 的注意力解码器。
    encoder = d2l.Seq2SeqEncoder(
        len(src_vocab), embed_size, num_hiddens, num_layers, dropout)
    decoder = Seq2SeqAttentionDecoder(
        len(tgt_vocab), embed_size, num_hiddens, num_layers, dropout)
    net = d2l.EncoderDecoder(encoder, decoder)
    history = train_seq2seq(net, train_iter, lr, args.epochs, tgt_vocab, device)
    config = dict(embed_size=embed_size, num_hiddens=num_hiddens,
                  num_layers=num_layers, dropout=dropout, num_steps=num_steps,
                  batch_size=batch_size, lr=lr, num_epochs=args.epochs,
                  num_examples=len(train_iter.dataset), seed=42)
    save_training_results(net, src_vocab, tgt_vocab, history, config,
                          args.output_dir)
    translate_examples(net, src_vocab, tgt_vocab, num_steps, device,
                       args.output_dir)
    print(f'模型、训练记录、翻译示例和两张图片已保存到：'
          f'{args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
