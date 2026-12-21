"""No model or audio is needed to verify packing, random access and the cost calculation."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import collection
from collection import (A,pack,read_header,read_row,restored,full_bank,save_collection,audit,extract)
from test_capacity import data
from capacity import transcode


class Monitor(BytesIO):
    def __init__(self,raw):
        super().__init__(raw)
        self.calls=[]

    def read(self,*size):
        self.calls.append((self.tell(),*size))
        return super().read(*size)


class Packing(unittest.TestCase):
    def test_independent_rows(self):
        for m,t,d in [('qwen',256,4096),('dasheng',51,3584)]:
            row=data(m,t)
            other=data(m,t+2,8)
            factor=transcode(m,row,8)
            rows=[data(m,t,8),other,factor]
            bank=full_bank(m)
            out=BytesIO()
            report=pack(m,lambda:iter(rows),out)
            self.assertEqual(report['axes'],min(1056,16*d//t))
            self.assertEqual(out.tell(),report['total_bytes'])
            self.assertEqual(report['record_bytes'],d)
            self.assertEqual(report['baseline_bytes'],24*d)
            raw=out.getvalue()
            f=Monitor(raw)
            with patch.object(collection,'full_bank',side_effect=AssertionError('Full transform unavailable')):
                info,shared=read_header(m,f)
                self.assertEqual(info,report)
                k=info['axes']
                prefix=restored(shared)
                self.assertEqual(prefix['basis'].strides,bank['basis'].strides)
                self.assertTrue(np.array_equal(prefix['center'],bank['center']))
                for name in ('rms','basis'):
                    self.assertTrue(np.array_equal(bank[name][...,:k],prefix[name][...,:k]))
                    self.assertFalse(prefix[name][...,k:].any())
                self.assertEqual(sum(n for _,n in f.calls),report['shared_bytes'])
                f.calls.clear()
                record,h=read_row(m,f,info,1)
                self.assertEqual(record,other)
                self.assertEqual(f.calls,[(report['shared_bytes']+d,d)])
                for i in (True,-1,3):
                    with self.assertRaises(ValueError):read_row(m,f,info,i)
            result=audit(m,BytesIO(raw),rows.__getitem__)
            self.assertEqual(result['codecs'],{'frame':2,'factor':1})
            for bad in (raw[:10],raw[:-1],raw+b'x',raw[:123]+bytes([raw[123]^1])+raw[124:]):
                with self.assertRaises(ValueError):read_header(m,BytesIO(bad))
            with self.assertRaises(ValueError):
                read_header('dasheng' if m=='qwen' else 'qwen',BytesIO(raw))

    def test_write(self):
        folder=A/'build'
        folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            x,y,dest=[Path(tmp)/k for k in ('x','y','file')]
            x.write_bytes(data('qwen',256,8))
            y.write_bytes(data('qwen',257,4))
            with self.assertRaises(ValueError):save_collection('qwen',[x,y],dest)
            self.assertFalse(dest.exists())
            record=save_collection('qwen',[x],dest)
            self.assertEqual(record['axes'],32)
            self.assertEqual(record['break_even'],19)
            x.unlink()
            with self.assertRaises(FileExistsError):save_collection('qwen',[y],dest)
            self.assertEqual(extract('qwen',dest,0)[0],data('qwen',256,8))
            self.assertEqual(collection.digest_file(dest),record['sha256'])

    def test_no_unverified_second_pass(self):
        items=iter(([data('dasheng',51,8)],[data('dasheng',53,8)]))
        with self.assertRaises(ValueError):pack('dasheng',lambda:next(items),BytesIO())
        with self.assertRaises(ValueError):pack('dasheng',lambda:[],BytesIO())


if __name__=='__main__':unittest.main()
