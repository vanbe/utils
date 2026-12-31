"""Transcription live tinyasr : logique du worker, avec un faux moteur (ni modèle ni micro).

    python3 test/test_live_tinyasr.py
"""
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'actions', 'audio_utils'))
import live_tinyasr as T  # noqa: E402
import live_transcribe as L  # noqa: E402

RATE = 48000


class FakeSession:
    """Fige un mot par seconde entendue, nommé d'après sa langue et son rang."""
    def __init__(self, model, lang, low_cpu):
        self.lang, self.n, self.words = lang, 0, 0

    def push(self, x):
        self.n += x.size
        out = []
        while self.n >= (self.words + 1) * 16000:
            out.append({'type': 'commit', 'words': [{'text': f'{self.lang}{self.words}.', 'start': self.words + 0.1,
                                                     'end': self.words + 0.9}]})
            self.words += 1
        return out + [{'type': 'partial', 'open': [], 'tail': []}]

    def finish(self):
        return [{'type': 'commit', 'words': [{'text': 'fin.', 'start': self.words, 'end': self.n / 16000}]}]


class LiveTinyasr(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for name, value in (('_Session', FakeSession), ('languages', lambda: ['fr', 'en'])):
            p = mock.patch.object(T, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(T.TinyLiveTranscriber, '_model_for', lambda self, lang: None)
        p.start()
        self.addCleanup(p.stop)

    def make(self, kinds=('input', 'output'), lang='fr', lid=None):
        self.got = []
        cm = {'rate': RATE, 'total_channels': len(kinds),
              'sources': [{'index': i, 'kind': k, 'channel_start': i, 'channel_end': i + 1}
                          for i, k in enumerate(kinds)]}
        with mock.patch.object(T, '_Lid', lambda: lid):
            t = T.TinyLiveTranscriber(cm, self.got.append, os.path.join(self.dir.name, 'a.srt'), language=lang)
            t.start()
        return t

    def feed(self, t, seconds, n=2):
        rng = np.random.default_rng(0)
        for _ in range(int(seconds * 50)):
            t.feed_bytes((rng.normal(0, 2000, (RATE // 50, n))).astype('<i2').tobytes())

    def finals(self, label=None):
        return [(s['label'], round(s['start'], 1), s['text']) for s in self.got
                if not s['interim'] and label in (None, s['label'])]

    def test_canaux_et_fichiers(self):
        t = self.make()
        self.feed(t, 3)
        t.finalize()
        self.assertEqual([x[2] for x in self.finals('Moi')][:2], ['fr0.', 'fr1.'])
        self.assertEqual([x[2] for x in self.finals('Système')][:2], ['fr0.', 'fr1.'])
        self.assertTrue(os.path.exists(t.srt_path))
        with open(t.md_path, encoding='utf-8') as f:
            self.assertIn('**Système**', f.read())

    def test_pause_fige_et_garde_les_heures_du_fichier(self):
        t = self.make(('output',))
        self.feed(t, 2.5, 1)
        t.set_paused(True)
        self.feed(t, 5, 1)                      # ignoré : absent aussi du fichier audio
        t.set_paused(False)
        self.feed(t, 2.5, 1)
        t.finalize()
        starts = [s for _, s, _ in self.finals()]
        self.assertAlmostEqual(starts[3], 2.6, delta=0.1)      # 1er mot d'après la pause
        self.assertLess(starts[-1], 5.1)

    def test_auto_change_de_langue_sans_perdre_la_suite(self):
        class Lid:
            def detect(self, x, langs):
                return 'en', 0.99
        t = self.make(('output',), lang='auto', lid=Lid())
        self.feed(t, 8, 1)
        t.finalize()
        texts = [x[2] for x in self.finals()]
        self.assertTrue(texts[0].startswith('fr') and texts[-2].startswith('en'), texts)
        starts = [s for _, s, _ in self.finals()]
        self.assertEqual(starts, sorted(starts))

    def test_echo_des_haut_parleurs_jete(self):
        t = self.make()
        with mock.patch.object(t, '_is_echo', lambda mic, ref: True):
            self.feed(t, 3)
            t.finalize()
        self.assertEqual([x for x in self.finals('Moi') if x[2] != 'fin.'], [])
        self.assertTrue(self.finals('Système'))

    def test_md_ecrit_pendant_l_enregistrement(self):
        with mock.patch.object(L, '_LIVE_SAVE_S', 0.05):
            t = self.make(('output',))
            self.feed(t, 2, 1)
            for _ in range(100):
                if os.path.exists(t.md_path):
                    break
                time.sleep(0.02)
            with open(t.md_path, encoding='utf-8') as f:
                self.assertIn('fr0.', f.read())
            t.finalize()

    def test_md_porte_heures_langue_et_voix(self):
        class Lid:
            def detect(self, x, langs):
                return 'en', 0.99
        t = self.make(('output',), lang='auto', lid=Lid())
        self.feed(t, 8, 1)
        t.finalize()
        with open(t.md_path, encoding='utf-8') as f:
            md = f.read()
        head = md.split('\n')[2]
        self.assertRegex(head, r'^<!-- moteur=tinyasr date=\d{4}-\S+ langue=auto etat=termine langues=(fr,en|en,fr) voix=Système -->$')
        self.assertRegex(md, r'<!-- debut=0:00:00 fin=0:00:0\d langue=fr voix=Système -->\n\*\*Système\*\*: fr0\.')
        self.assertRegex(md, r'<!-- debut=0:00:0\d fin=0:00:0\d langue=en voix=Système -->\n\*\*Système\*\*: en')

    def test_md_sans_meta_ne_change_pas(self):
        from whisper_common import write_md
        path = os.path.join(self.dir.name, 'b.md')
        write_md(path, [{'start': 0, 'end': 90, 'label': 'A', 'text': 'un'}, {'start': 90, 'end': 200, 'label': 'A', 'text': 'deux'}])
        with open(path, encoding='utf-8') as f:
            self.assertEqual(f.read(), '# Transcription\n\n**A**: un deux\n')

    def test_langue_sans_modele(self):
        with self.assertRaises(RuntimeError):
            self.make(lang='nl')

    def test_reechantillonnage_sans_couture(self):
        for rate in (48000, 44100, 8000):
            r = T._Resampler(rate)
            x = np.sin(2 * np.pi * 440 * np.arange(rate * 2) / rate).astype(np.float32)
            y = np.concatenate([r.process(b) for b in np.array_split(x, 173)])
            self.assertLess(abs(y.size - 32000), 40)
            want = np.sin(2 * np.pi * 440 * np.arange(y.size) / 16000)
            self.assertLess(np.abs(y - want)[100:].max(), 0.05, rate)


if __name__ == '__main__':
    unittest.main()
