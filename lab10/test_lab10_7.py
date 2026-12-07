"""验证 Transformer 的因果性、填充掩码、缓存一致性及梯度。

运行：python lab10/test_lab10_7.py
"""

from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab10_7_common import PositionalEncoding, build_model


class TransformerBehaviorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = dict(key_size=8, query_size=8, value_size=8,
                           num_hiddens=8, norm_shape=[8], ffn_num_input=8,
                           ffn_num_hiddens=16, num_heads=2,
                           num_layers=2, dropout=0)
        self.net = build_model(13, 17, self.config)
        self.source = torch.randint(0, 13, (2, 5))
        self.target = torch.randint(0, 17, (2, 7))
        self.valid_lens = torch.tensor([5, 3])

    @torch.no_grad()
    def test_positional_offset_and_buffer(self):
        # 奇数特征数也可编码；分块位置应与整段位置完全相同。
        encoding = PositionalEncoding(7, 0, max_len=20)
        X = torch.zeros(2, 7, 7)
        whole = encoding(X)
        chunks = torch.cat((encoding(X[:, :3]), encoding(X[:, 3:], offset=3)), dim=1)
        torch.testing.assert_close(whole, chunks)
        self.assertIn('P', dict(encoding.named_buffers()))
        self.assertEqual(list(encoding.parameters()), [])
        with self.assertRaises(ValueError):
            encoding(X, offset=15)

    @torch.no_grad()
    def test_full_chunked_and_incremental_decoding_agree(self):
        self.net.eval()
        memory = self.net.encoder(self.source, self.valid_lens)
        decoder = self.net.decoder
        full, _ = decoder(self.target, decoder.init_state(memory, self.valid_lens))
        for chunk_sizes in ([1] * 7, [2, 3, 2]):
            state = decoder.init_state(memory, self.valid_lens)
            pieces = []
            for tokens in self.target.split(chunk_sizes, dim=1):
                output, state = decoder(tokens, state)
                pieces.append(output)
            torch.testing.assert_close(full, torch.cat(pieces, dim=1),
                                       rtol=1e-5, atol=1e-6)
            for cache in state[2]:
                self.assertEqual(tuple(cache.shape), (2, 7, 8))
        # 新句子必须重新创建缓存。
        self.assertTrue(all(x is None for x in decoder.init_state(memory, self.valid_lens)[2]))

    @torch.no_grad()
    def test_future_targets_cannot_change_earlier_logits(self):
        altered = self.target.clone()
        altered[:, 3:] = (altered[:, 3:] + 1) % 17
        for training in (True, False):
            self.net.train(training)  # dropout=0，训练及评估都应满足因果约束。
            original, _ = self.net(self.source, self.target, self.valid_lens)
            changed, _ = self.net(self.source, altered, self.valid_lens)
            torch.testing.assert_close(original[:, :3], changed[:, :3])
            self.assertFalse(torch.allclose(original[:, 3:], changed[:, 3:]))
            for weights in self.net.decoder.attention_weights[0]:
                self.assertEqual(torch.count_nonzero(torch.triu(weights, diagonal=1)).item(), 0)

    @torch.no_grad()
    def test_source_padding_cannot_change_valid_outputs(self):
        self.net.eval()
        changed_source = self.source.clone()
        changed_source[1, 3:] = (changed_source[1, 3:] + 1) % 13
        memory = self.net.encoder(self.source, self.valid_lens)
        changed_memory = self.net.encoder(changed_source, self.valid_lens)
        torch.testing.assert_close(memory[1, :3], changed_memory[1, :3])
        original, _ = self.net(self.source, self.target, self.valid_lens)
        changed, _ = self.net(changed_source, self.target, self.valid_lens)
        torch.testing.assert_close(original, changed)
        for weights in self.net.decoder.attention_weights[1]:
            self.assertEqual(torch.count_nonzero(weights[2:, :, 3:]).item(), 0)

    def test_training_reaches_every_parameter(self):
        self.net.train()
        logits, _ = self.net(self.source, self.target, self.valid_lens)
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), self.target)
        loss.backward()
        for name, parameter in self.net.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(self.net.decoder.blks[0].attention2.W_q.weight.grad.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
