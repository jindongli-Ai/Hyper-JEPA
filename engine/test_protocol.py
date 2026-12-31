"""D11 shape, temporal isolation, schedule and checkpoint compatibility."""
from pathlib import Path
import tempfile
import unittest

import torch
from train import BlockActionEncoder, World, epoch_lr, load_model


class ProtocolTest(unittest.TestCase):
    def test_local_action(self):
        encoder = BlockActionEncoder(25)
        x = torch.randn(4, 3, 25, requires_grad=True)
        out = encoder(x)
        self.assertEqual(out.shape, (4, 3, 192))
        out[:, 1].square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[:, 1].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, (0, 2)].abs().sum().item(), 0)

    def test_loading(self):
        for encoder in ('mlp', 'conv'):
            kw = dict(adim=5, arm='hyp_time', size=28, depth=1, pdepth=1)
            if encoder == 'conv':
                kw['action_encoder'] = encoder
            model = World(**kw).eval()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'example.pt'
                torch.save(dict(meta=kw, state=model.state_dict()), path)
                restored, _ = load_model(path, 'cpu')
            z, a = torch.randn(3, 3, 192), torch.randn(3, 3, 25)
            with torch.no_grad():
                torch.testing.assert_close(model.predict(z, a), restored.predict(z, a))

    def test_schedule(self):
        rates = [epoch_lr(1., i, 100, 10) for i in range(100)]
        self.assertEqual(rates[0], .1)
        self.assertEqual(rates[9], 1.)
        self.assertEqual(max(rates), 1.)
        self.assertGreater(rates[-1], 0.)
        self.assertEqual(rates[9:], sorted(rates[9:], reverse=True))
        with self.assertRaises(ValueError):
            epoch_lr(1., 0, 10, 10)


if __name__ == '__main__':
    unittest.main()
