"""10.7.6：训练 Transformer、预测英法翻译并可视化三类注意力。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html
默认：2层、4头、H=32、FFN=64、dropout=0.1、lr=0.005、200轮。
快速检查：python lab10.7.6.py --epochs 3
已有模型预测：python lab10.7.6.py --predict-only --sentence "I'm home."
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from d2l import torch as d2l

from lab10_7_common import OUTPUT_DIR, build_model, load_lab, textbook_config


# 强制教学、掩码损失、Adam、梯度裁剪与 10.4.3 相同，复用已有训练函数。
# train_seq2seq 会初始化所有 Linear，包括 Transformer 的注意力和 FFN。
previous_training = load_lab('lab10.4.3.py')
load_data_nmt = previous_training.load_data_nmt
train_seq2seq = previous_training.train_seq2seq


def save_training_results(net, src_vocab, tgt_vocab, history, config, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_type='transformer', config=config,
                    model_state_dict=net.state_dict(),
                    src_idx_to_token=src_vocab.idx_to_token,
                    tgt_idx_to_token=tgt_vocab.idx_to_token), output_dir / 'model.pt')
    with (output_dir / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'loss', 'tokens_per_sec'])
        writer.writeheader()
        writer.writerows(history)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row['epoch'] for row in history], [row['loss'] for row in history])
    ax.set(xlabel='epoch', ylabel='loss (textbook metric)',
           title='Transformer training: section 10.7.6')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / 'loss.png', dpi=150)
    plt.close(fig)


def restore_vocab(tokens):
    vocab = d2l.Vocab()
    vocab.idx_to_token = list(tokens)
    vocab.token_to_idx = {token: i for i, token in enumerate(tokens)}
    return vocab


def load_trained_model(path, device):
    if not path.is_file():
        raise FileNotFoundError(f'找不到模型：{path}，请先运行本节训练。')
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get('model_type') != 'transformer':
        raise ValueError('该模型文件不是本节的 Transformer 模型')
    config = checkpoint['config']
    src_vocab = restore_vocab(checkpoint['src_idx_to_token'])
    tgt_vocab = restore_vocab(checkpoint['tgt_idx_to_token'])
    net = build_model(len(src_vocab), len(tgt_vocab), config['model']).to(device)
    net.load_state_dict(checkpoint['model_state_dict'], strict=True)
    net.eval()
    return net, src_vocab, tgt_vocab, config


@torch.no_grad()
def predict_translation(net, sentence, src_vocab, tgt_vocab, num_steps, device):
    """源句只编码一次；以 <bos> 开始，带缓存逐词贪心预测。"""
    net.eval()
    source_tokens = d2l.preprocess_nmt(sentence).split()
    if not source_tokens:
        raise ValueError('请输入非空英文句子')
    source_tokens = (source_tokens + ['<eos>'])[:num_steps]
    valid_lens = torch.tensor([len(source_tokens)], device=device)
    source_ids = d2l.truncate_pad(src_vocab[source_tokens], num_steps, src_vocab['<pad>'])
    enc_X = torch.tensor([source_ids], dtype=torch.long, device=device)
    encoded = net.encoder(enc_X, valid_lens)
    state = net.decoder.init_state(encoded, valid_lens)
    dec_X = torch.tensor([[tgt_vocab['<bos>']]], dtype=torch.long, device=device)
    output_ids, input_labels, attention_seq = [], [], []
    for _ in range(num_steps):
        input_labels.append(tgt_vocab.to_tokens(int(dec_X.item())))
        logits, state = net.decoder(dec_X, state)
        # 每一步有两类注意力，各类又有多层；复制到 CPU 留作可视化。
        attention_seq.append([[w.detach().cpu().clone() for w in kind]
                              for kind in net.decoder.attention_weights])
        dec_X = logits.argmax(dim=-1)
        prediction = int(dec_X.item())
        if prediction == tgt_vocab['<eos>']:
            break
        output_ids.append(prediction)

    num_layers, num_heads = net.decoder.num_layers, net.decoder.num_heads
    num_queries = len(attention_seq)  # 包括预测到 <eos> 的一步（如果有）。
    # 逐词预测时第t步只有 t+1 个历史键；将未出现的位置填0组成方阵。
    self_weights = torch.zeros(num_layers, num_heads, num_queries, num_queries)
    cross_weights = torch.zeros(num_layers, num_heads, num_queries, num_steps)
    for t, step in enumerate(attention_seq):
        for layer in range(num_layers):
            self_weights[layer, :, t, :t + 1] = step[0][layer][:, 0, :]
            cross_weights[layer, :, t, :] = step[1][layer][:, 0, :]
    encoder_weights = torch.stack([
        w.detach().cpu().reshape(num_heads, num_steps, num_steps)
        for w in net.encoder.attention_weights])
    # 热图保留真正的源位置，省略填充查询和填充键。
    source_len = len(source_tokens)
    traces = dict(source_tokens=source_tokens, decoder_inputs=input_labels,
                  encoder=encoder_weights[:, :, :source_len, :source_len],
                  decoder_self=self_weights,
                  decoder_cross=cross_weights[:, :, :, :source_len])
    return ' '.join(tgt_vocab.to_tokens(output_ids)), traces


def plot_attention(weights, xlabels, ylabels, title, path):
    """每行对应一层，每列对应一个头；权重形状为 (层, 头, 查询, 键)。"""
    num_layers, num_heads = weights.shape[:2]
    fig, axes = plt.subplots(num_layers, num_heads, squeeze=False,
                             figsize=(3 * num_heads, 2.8 * num_layers))
    for layer in range(num_layers):
        for head in range(num_heads):
            ax = axes[layer, head]
            pcm = ax.imshow(weights[layer, head].numpy(), cmap='Reds',
                            aspect='auto', vmin=0, vmax=1)
            ax.set(title=f'Layer {layer + 1}, head {head + 1}',
                   xticks=range(len(xlabels)), xticklabels=xlabels,
                   yticks=range(len(ylabels)), yticklabels=ylabels)
            ax.tick_params(axis='x', labelrotation=45, labelsize=8)
            ax.tick_params(axis='y', labelsize=8)
            if layer == num_layers - 1:
                ax.set_xlabel('Keys')
            if head == 0:
                ax.set_ylabel('Queries')
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 0.94, 0.95))
    cax = fig.add_axes([0.95, 0.15, 0.012, 0.65])
    fig.colorbar(pcm, cax=cax, label='Weight')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def translate_and_plot(net, src_vocab, tgt_vocab, config, output_dir, sentences=None):
    examples = [('go .', 'va !'), ('i lost .', "j'ai perdu ."),
                ("he's calm .", 'il est calme .'), ("i'm home .", 'je suis chez moi .')]
    if sentences:
        examples = [(sentence, None) for sentence in sentences]
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(net.parameters()).device
    results = []
    for source, reference in examples:
        translation, traces = predict_translation(
            net, source, src_vocab, tgt_vocab, config['num_steps'], device)
        record = dict(source=source, translation=translation)
        message = f'{source} => {translation or "<empty>"}'
        if reference is not None:
            score = (d2l.bleu(translation, reference, k=2)
                     if len(translation.split()) >= 2 else 0.0)
            record.update(reference=reference, bleu=score)
            message += f', BLEU-2 {score:.3f}'
        print(message)
        results.append(record)
    print('示例 BLEU 用于观察训练效果，不代表独立测试集上的泛化能力。')
    with (output_dir / 'translations.json').open('w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 和教材一致，可视化最后一句翻译的三类注意力。
    source, inputs = traces['source_tokens'], traces['decoder_inputs']
    plot_attention(traces['encoder'], source, source,
                   'Encoder self-attention', output_dir / 'encoder_attention.png')
    plot_attention(traces['decoder_self'], inputs, inputs,
                   'Decoder causal self-attention', output_dir / 'decoder_self_attention.png')
    plot_attention(traces['decoder_cross'], source, inputs,
                   'Decoder cross-attention', output_dir / 'decoder_cross_attention.png')
    # 解码器热图的查询标签是实际输入：<bos>、已生成的词元……
    # 每一行的输出用于预测下一个词；对齐方式与教材一致。
    traces['sentence'] = examples[-1][0]
    traces['translation'] = results[-1]['translation']
    torch.save(traces, output_dir / 'attention.pt')


def main():
    parser = argparse.ArgumentParser(description='10.7.6：训练及预测英法 Transformer')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--num-examples', type=int, default=600)
    parser.add_argument('--layers', type=int, default=2, help='编码器和解码器层数')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--predict-only', action='store_true', help='只加载模型预测')
    parser.add_argument('--checkpoint', type=Path, help='预测模型路径，默认输出目录/model.pt')
    parser.add_argument('--sentence', action='append', help='英文句子，可重复指定')
    args = parser.parse_args()
    if min(args.epochs, args.num_examples, args.layers, args.threads) <= 0:
        parser.error('epochs、num-examples、layers、threads 必须为正整数')
    if args.checkpoint and not args.predict_only:
        parser.error('--checkpoint 用于 --predict-only；本节训练从新模型开始')
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    device = d2l.try_gpu()
    if args.predict_only:
        path = args.checkpoint or args.output_dir / 'model.pt'
        net, src_vocab, tgt_vocab, config = load_trained_model(path, device)
        print(f'已加载训练 {config["num_epochs"]} 轮的模型；设备：{device}')
    else:
        model_config = textbook_config(num_layers=args.layers)
        num_steps, batch_size, lr = 10, 64, 0.005
        train_iter, src_vocab, tgt_vocab = load_data_nmt(
            batch_size, num_steps, args.num_examples)
        net = build_model(len(src_vocab), len(tgt_vocab), model_config)
        print(f'设备：{device}；训练轮数：{args.epochs}；层数：{args.layers}；'
              f'样本数：{len(train_iter.dataset)}；词表：{len(src_vocab)}/{len(tgt_vocab)}',
              flush=True)
        history = train_seq2seq(net, train_iter, lr, args.epochs, tgt_vocab, device)
        config = dict(model=model_config, num_steps=num_steps, batch_size=batch_size,
                      lr=lr, num_epochs=args.epochs,
                      num_examples=len(train_iter.dataset), seed=42)
        save_training_results(net, src_vocab, tgt_vocab, history, config, args.output_dir)
    translate_and_plot(net, src_vocab, tgt_vocab, config, args.output_dir, args.sentence)
    print(f'结果已保存到：{args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
