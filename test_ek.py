import unittest,random
from ek import Ek
from tokenizers import Tokenizer

class TestEk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Ek()
        cls.base=Tokenizer.from_file('models/bpe.json')

    def test_roundtrip(self):
        r=random.Random(66)
        samples=['','İIıi I\u0307','👩🏽‍💻🇹🇷','Ankara’da   12.345,67 TL','\x00\t\n\r\n','<|endoftext|>',"Ankara'dakilerden", 'a'*10000]
        for _ in range(1000):
            samples.append(''.join(chr(c) for c in r.choices(range(0x110000),k=32) if not 0xd800<=c<=0xdfff))
        for s in samples:
            ids=self.m.encode(s)
            self.assertEqual(self.m.decode(ids),s)
            self.assertLessEqual(len(ids),len(self.base.encode(s).ids))
            self.assertTrue(all(0<=i<self.m.bos for i in ids))

    def test_special(self):
        self.assertEqual(self.m.vocab_size,52003)
        for i in [-1,52000,52001,52002,52003]:
            with self.assertRaises(ValueError): self.m.decode([i])

    def test_optimal(self):
        vocab=set(self.m.tokens)
        for w in [' öğrencilerimizden',' açık','zaman','şığ','evler','mahalle',' kitabı','gelmeyecek']:
            for s,_ in self.m.pre.pre_tokenize_str(w):
                def exhaustive(x):
                    if not x:return 0
                    return 1+min(exhaustive(x[i:]) for i in range(1,len(x)+1) if x[:i] in vocab)
                self.assertEqual(len(self.m.split(s)),exhaustive(s))
