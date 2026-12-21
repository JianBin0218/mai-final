"""Small checks for an exhaustive partition of saved and lost short answers."""
import unittest
import numpy as np
from word_agreement import counts, normal, verify, PARTS, FIELDS


def reply(s):
    return dict(ids=list(s.encode()),text=s)


class Tests(unittest.TestCase):
    def test_cell_assignment(self):
        refs=['2','pair','2']
        x=np.stack([counts(reply(a),reply(b),refs) for a,b in (
            ('two','２!'),('two','PAIR'),('2','two sounds'),
            ('bell','Bell.'),('bell','four'),('bell','two'))])
        verify(x)
        np.testing.assert_array_equal(x[:,:6],np.eye(len(PARTS),dtype=int))
        np.testing.assert_array_equal(x[:,FIELDS.index('token_same')],0)
        self.assertEqual(x[0,FIELDS.index('literal')],0)
        self.assertEqual(x[1,FIELDS.index('literal')],1)
        verify(x-x[::-1])
        self.assertEqual(normal('Both_multiple instruments!'),'both multiple instruments')

    def test_wrong_repeated_answer(self):
        x=counts(reply('none'),reply('none'),['duck','goose','bird'])
        self.assertEqual(x[PARTS.index('same_wrong')],1)
        self.assertEqual(x[FIELDS.index('token_same')],1)
        self.assertEqual(x[FIELDS.index('any')],0)


if __name__=='__main__':unittest.main()
