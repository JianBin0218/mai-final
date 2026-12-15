"""Byte-level reference tests, including odd payload lengths and the two-byte overlap."""
import unittest
import numpy as np
import torch
from worker import A
from acoustic import state,config
from memory import write_record,unpack


class Format(unittest.TestCase):
    def test_real_widths(self):
        for m in ('qwen','dasheng'):
            bank=state(m,'cpu')
            d=len(bank['center'])
            for t in ((256,250,224,175,125) if m=='qwen' else (51,50,45,35,25)):
                rng=torch.Generator(device='cpu').manual_seed(t)
                frames=torch.randn((t,d),generator=rng).bfloat16()
                for mode in ('q4','q8','bf'):
                    self.check(bank,frames,mode)

    def check(self,bank,x,mode):
        t,d=x.shape
        z=write_record(x,bank,mode)
        self.assertEqual(z.numel(),8*d)
        bits=dict(q4=4,q8=8,bf=16)[mode]
        r=min(1056,64*d//(bits*t))
        self.assertEqual(config(d,mode,t),(t,r,bits))
        h=(x.float()-bank['center'])@bank['basis'][:,:r]
        scale=bank['rms'][:r].numpy()
        val=h.numpy()
        raw=z.numpy().tobytes()
        room=(8*d-2)*8//bits
        self.assertEqual(int.from_bytes(raw[-2:],'little'),t)
        if mode=='q4':
            codes=np.rint(np.sqrt(np.abs(val/scale))*3.4).clip(0,7)*np.sign(val)
            flat=(codes+7).astype(int).flatten()
            payload=np.frombuffer(raw[:-2],np.uint8)
            read=np.stack([payload%16,payload//16],axis=1).flatten()
            recovered=np.sign(codes)*np.square(codes/3.4)*scale
        elif mode=='q8':
            codes=np.rint(val/scale*26.).clip(-127,127).astype(np.int8)
            flat=codes.flatten()
            read=np.frombuffer(raw[:-2],np.int8)
            recovered=(codes.astype(np.float32)/26.)*scale
        else:
            flat=h.bfloat16().view(torch.int16).flatten().numpy()
            read=np.frombuffer(raw[:-2],np.int16)
            recovered=h.bfloat16().float().numpy()
        self.assertTrue(np.array_equal(read[:len(flat)],flat[:room]))
        self.assertFalse(read[len(flat):].any())
        recovered.reshape(-1)[room:]=0
        original=z.clone()
        reference=(torch.from_numpy(recovered)@bank['basis'][:,:r].T+bank['center']).bfloat16()
        result=unpack(z,bank,mode)
        self.assertTrue(torch.equal(result,reference),(t,d,mode))
        self.assertTrue(torch.equal(z,original))
        self.assertEqual(result.shape,x.shape)

    def test_invalid(self):
        bank=state('qwen','cpu')
        size=8*len(bank['center'])
        with self.assertRaises(ValueError):unpack(torch.zeros(size,dtype=torch.uint8),bank)
        with self.assertRaises(AssertionError):unpack(torch.zeros(size+1,dtype=torch.uint8),bank)

if __name__=='__main__':unittest.main()
