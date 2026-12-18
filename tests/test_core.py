import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import torch
from core import tile, exp_tv, objective

class CoreTests(unittest.TestCase):
    def test_repeat_and_gradient(self):
        p=torch.tensor([1.,2.],requires_grad=True)
        y=tile(p,5)
        self.assertEqual(y.tolist(),[1.,2.,1.,2.,1.])
        y.sum().backward(); self.assertEqual(p.grad.tolist(),[3.,2.])

    def test_piecewise_priority(self):
        p=torch.tensor([.1,-.2,-.1,.1],dtype=torch.float64,requires_grad=True)
        expected=2*torch.expm1(torch.tensor(.1,dtype=torch.float64))/4
        self.assertAlmostEqual(exp_tv(p).item(),expected.item(),places=12)
        exp_tv(p).backward(); self.assertTrue(torch.isfinite(p.grad).all())

    def test_zero_and_invalid(self):
        self.assertEqual(exp_tv(torch.zeros(3200)).item(),0.)
        with self.assertRaises(ValueError): tile(torch.tensor([]),10)

    def test_input_gradient_through_frozen_model(self):
        m=torch.nn.Linear(8,3); m.requires_grad_(False)
        x=torch.arange(8,dtype=torch.float32)[None,:]/8
        p=torch.zeros(2,requires_grad=True)
        clean=m(x).detach(); protected=m(x+tile(p,8))
        # Nonzero initial perturbation is needed to avoid cosine's stationary maximum.
        p.data.add_(torch.tensor([.001,-.001]))
        protected=m(x+tile(p,8))
        objective(clean,protected,p).backward()
        self.assertTrue(p.grad.abs().sum()>0)
        self.assertTrue(all(q.grad is None for q in m.parameters()))

if __name__=='__main__': unittest.main()
