#!/usr/bin/env python3
"""
live_tinyasr.py — transcription live par canal avec tinyasr (moteur par défaut).

Même interface que `live_transcribe.LiveTranscriber` (Whisper), dont il hérite :
désentrelaçage, AEC, libellés, garde anti-écho, .srt/.md. Ce qui change :
  - vrai flux : une session tinyasr par canal, le texte sort pendant qu'on parle ;
  - CPU seul, ~120 Mo par modèle, aucun GPU ni torch ;
  - la parole est détectée par Silero (dans tinyasr), pas par un seuil d'énergie :
    un micro réglé bas n'est plus pris pour du silence.

UNE langue par session. En « auto », tinylid écoute chaque canal et relance la
session dans l'autre langue, en rejouant ce qui n'était pas encore figé.

Limite mesurée (2026-12) : au casque ≈ Whisper large-v3 ; micro LOINTAIN (salle,
cours) → un quart des mots perdus : pour cela, retranscrire en différé.

Bibliothèque et modèles : `tinyasr/build.sh` → `vendor/tinyasr/`.
"""

import ctypes as C
import json
import os
import subprocess
import threading

import numpy as np

from live_transcribe import LiveTranscriber, _Ring, _env

_HERE = os.path.dirname(os.path.abspath(__file__))
_DIR = os.path.join(_HERE, '..', '..', 'vendor', 'tinyasr')
_LIB = os.path.join(_DIR, 'libtinyasr.so')
BUILD_SCRIPT = os.path.join(_HERE, 'tinyasr', 'build.sh')

# Langue → fichier de modèle (ceux que build.sh télécharge).
_MODEL_OF = {'fr': 'fr-de', 'de': 'fr-de',
             'en': 'en-es-it-pt', 'es': 'en-es-it-pt', 'it': 'en-es-it-pt', 'pt': 'en-es-it-pt',
             'nl': 'nl-sv-no-da-is-af'}

_SR = 16000
_KEEP_S = 60.0          # audio gardé par canal (écho, voix, reprise dans une autre langue)
_PUSH_S = 0.1           # le son est donné au moteur par blocs de cette durée
_LONG_S = 12.0          # un passage figé plus long est coupé à ses fins de phrase
_LID_EVERY_S = 4.0      # mode auto : une écoute de la langue toutes les N s de son
_LID_WINDOW_S = 12.0
_LID_MIN_SPEECH_S = 3.0
_LID_SURE = 0.85        # probabilité exigée pour changer de langue


def languages() -> list:
    """Langues utilisables ici (modèle présent)."""
    return [l for l, m in _MODEL_OF.items()
            if os.path.exists(os.path.join(_DIR, 'models', m + '.tzf'))]


def available() -> bool:
    return (os.path.exists(_LIB) and bool(languages())
            and os.path.exists(os.path.join(_DIR, 'models', 'silero_vad.onnx')))


def build() -> bool:
    """Installe le moteur (progression à l'écran)."""
    return subprocess.run(['bash', BUILD_SCRIPT], stdin=subprocess.DEVNULL).returncode == 0 and available()


# ---------------------------------------------------------------------------
# Liaison C (tinyasr.h / tinylid.h). ctypes rend le GIL pendant les appels.
# ---------------------------------------------------------------------------

_lib = None
_PF = C.POINTER(C.c_float)


def _load_lib():
    global _lib
    if _lib is None:
        lib = C.CDLL(_LIB)
        for name, res, args in (
                ('tinyasr_load_file', C.c_void_p, [C.c_char_p, C.c_char_p, C.c_char_p, C.c_size_t]),
                ('tinyasr_set_threads', None, [C.c_void_p, C.c_uint32]),
                ('tinyasr_free', None, [C.c_void_p]),
                ('tinyasr_session_new', C.c_void_p, [C.c_void_p, C.c_char_p, C.c_void_p, C.c_uint32,
                                                     C.c_int, C.c_char_p, C.c_size_t]),
                ('tinyasr_session_push', C.c_char_p, [C.c_void_p, _PF, C.c_size_t]),
                ('tinyasr_session_finish', C.c_char_p, [C.c_void_p]),
                ('tinyasr_session_free', None, [C.c_void_p]),
                ('tinylid_load', C.c_void_p, [C.c_char_p, C.c_size_t]),
                ('tinylid_set_vad', C.c_int32, [C.c_void_p, C.c_char_p, C.c_size_t]),
                ('tinylid_speech', C.c_int64, [C.c_void_p, _PF, C.c_size_t, _PF]),
                ('tinylid_detect', C.c_int32, [C.c_void_p, _PF, C.c_size_t, C.c_char_p, C.c_char_p,
                                               C.c_size_t, _PF]),
                ('tinylid_free', None, [C.c_void_p])):
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        _lib = lib
    return _lib


def _ptr(x: np.ndarray):
    return x.ctypes.data_as(_PF)


class _Model:
    """Un modèle chargé ; libéré quand plus personne ne s'en sert (cache et sessions)."""
    def __init__(self, name: str, threads: int):
        self.lib, err = _load_lib(), C.create_string_buffer(512)
        path = os.path.join(_DIR, 'models', name + '.tzf')
        self.h = self.lib.tinyasr_load_file(
            os.fsencode(path), os.fsencode(os.path.join(_DIR, 'models', 'silero_vad.onnx')), err, 512)
        if not self.h:
            raise RuntimeError(f'tinyasr, modèle {name} : {err.value.decode("utf-8", "replace")}')
        self.lib.tinyasr_set_threads(self.h, threads)

    def __del__(self):
        if getattr(self, 'h', None):
            self.lib.tinyasr_free(self.h)
            self.h = None


class _Session:
    """Une langue, un canal. `push`/`finish` rendent la liste des événements."""
    def __init__(self, model: _Model, lang: str, low_cpu: bool):
        self.model, self.lib, err = model, model.lib, C.create_string_buffer(512)
        self.h = self.lib.tinyasr_session_new(model.h, lang.encode(), None, 0, int(low_cpu), err, 512)
        if not self.h:
            raise RuntimeError(f'tinyasr : {err.value.decode("utf-8", "replace")}')

    def push(self, x: np.ndarray) -> list:
        x = np.ascontiguousarray(x, dtype=np.float32)
        return json.loads(self.lib.tinyasr_session_push(self.h, _ptr(x), x.size) or b'[]')

    def finish(self) -> list:
        return json.loads(self.lib.tinyasr_session_finish(self.h) or b'[]')

    def __del__(self):
        if getattr(self, 'h', None):
            self.lib.tinyasr_session_free(self.h)
            self.h = None


class _Lid:
    """Quelle langue, parmi celles demandées ?"""
    def __init__(self):
        self.lib = _load_lib()
        with open(os.path.join(_DIR, 'models', 'tinylid.bin'), 'rb') as f:
            data = f.read()
        self.h = self.lib.tinylid_load(data, len(data))
        if not self.h:
            raise RuntimeError('tinylid : modèle illisible')
        with open(os.path.join(_DIR, 'models', 'silero_vad.onnx'), 'rb') as f:
            data = f.read()
        self.lib.tinylid_set_vad(self.h, data, len(data))

    def detect(self, x: np.ndarray, langs: list) -> tuple:
        """(langue, probabilité), ou (None, 0) s'il y a trop peu de parole pour juger."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        heard = np.zeros(x.size, dtype=np.float32)
        if x.size == 0 or self.lib.tinylid_speech(self.h, _ptr(x), x.size, _ptr(heard)) < _LID_MIN_SPEECH_S * _SR:
            return None, 0.0
        out, p = C.create_string_buffer(32), C.c_float()
        if self.lib.tinylid_detect(self.h, _ptr(x), x.size, ','.join(langs).encode(), out, 32, C.byref(p)) != 1:
            return None, 0.0
        return out.value.decode(), p.value

    def __del__(self):
        if getattr(self, 'h', None):
            self.lib.tinylid_free(self.h)
            self.h = None


_CACHE: dict = {}        # modèles gardés entre deux enregistrements (« Nouvelle session »)


def unload_models() -> bool:
    had = bool(_CACHE)
    _CACHE.clear()
    return had


# ---------------------------------------------------------------------------

class _Resampler:
    """Vers 16 kHz, bloc par bloc, sans couture ni dérive : passe-bas puis interpolation."""
    def __init__(self, rate: int, taps: int = 63):
        self.step = rate / _SR
        self.fir = None
        if rate > _SR:
            n = np.arange(taps) - (taps - 1) / 2
            h = np.sinc(2 * 7200 / rate * n) * np.hamming(taps)
            self.fir = (h / h.sum()).astype(np.float32)
            self.tail = np.zeros((taps - 1) // 2, dtype=np.float32)   # centré : pas de retard
        self.buf = np.zeros(0, dtype=np.float32)      # son filtré pas encore consommé
        self.pos = 0.0                                # prochaine sortie, en échantillons de buf

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.step == 1.0:
            return x
        if self.fir is not None:
            joined = np.concatenate((self.tail, x))
            if joined.size < self.fir.size:
                self.tail = joined
                return np.zeros(0, dtype=np.float32)
            x = np.convolve(joined, self.fir, 'valid').astype(np.float32)
            self.tail = joined[-(self.fir.size - 1):]
        self.buf = np.concatenate((self.buf, x))
        n = int((self.buf.size - 1 - self.pos) // self.step) + 1 if self.buf.size > self.pos + 1 else 0
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        at = self.pos + np.arange(n) * self.step
        i = np.minimum(at.astype(np.int64), self.buf.size - 2)
        frac = (at - i).astype(np.float32)
        out = self.buf[i] * (1 - frac) + self.buf[i + 1] * frac
        self.pos += n * self.step
        drop = min(int(self.pos), self.buf.size - 1)
        self.buf, self.pos = self.buf[drop:], self.pos - drop
        return out


class _Channel:
    """État d'un canal dans le worker. Positions en échantillons 16 kHz depuis le début."""
    def __init__(self, lang: str):
        self.lang = lang
        self.session = None
        self.base = 0            # position où la session en cours a commencé
        self.ring = _Ring(int(_KEEP_S * _SR))
        self.done = 0            # fin du dernier mot figé
        self.lid_at = 0          # dernière écoute de la langue


def _segments(words: list) -> list:
    """[(début, fin, texte)] : un passage figé, coupé à ses fins de phrase s'il est long."""
    out, cur = [], []
    whole = bool(words) and words[-1]['end'] - words[0]['start'] <= _LONG_S
    for w in words:
        cur.append(w)
        if not whole and w['text'].rstrip('»"” ').endswith(('.', '?', '!', '…')):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    res = []
    for ws in out:
        text = ''.join(('' if w.get('join') else ' ') + w['text'] for w in ws).strip()
        if text:
            res.append((ws[0]['start'], ws[-1]['end'], text))
    return res


class TinyLiveTranscriber(LiveTranscriber):
    engine = 'tinyasr'
    drop_short_repeats = False       # n'invente pas dans les silences : deux « Oui. » sont deux « Oui. »

    def __init__(self, channel_map: dict, on_segment, srt_path: str,
                 language: str | None = 'fr', model_name: str | None = None,
                 aec: bool = False, diarize: bool = False):
        super().__init__(channel_map, on_segment, srt_path, language=language,
                         model_name='tinyasr', aec=aec, diarize=diarize)
        have = languages()
        if self.language:
            self.langs = [self.language]
        else:                                    # auto : la première sert de départ
            self.langs = [l.strip() for l in _env('LIVE_TRANSCRIBE_LANGS', 'fr,en').split(',') if l.strip()]
        missing = [l for l in self.langs if l not in have]
        if missing or not self.langs:
            raise RuntimeError(f'tinyasr : pas de modèle pour {", ".join(missing) or "cette langue"} '
                               f'(disponibles : {", ".join(have) or "aucun"})')
        cores = os.cpu_count() or 2
        self._threads = max(1, min(4, cores - 1))
        self._low_cpu = cores <= 4
        self._lid = None
        self._res = {s['index']: _Resampler(self.rate) for s in self.sources}
        self._wait = {s['index']: [] for s in self.sources}      # blocs 16 kHz à envoyer
        self._chan = {s['index']: _Channel(self.langs[0]) for s in self.sources}
        # Le garde anti-écho relit le son APRÈS que le moteur a figé la phrase, donc plus
        # tard que Whisper : historique plus long, et lu depuis le worker → verrou.
        self._ring_lock = threading.Lock()
        if self.echo_gate:
            keep = int(_KEEP_S * self.rate)
            self._ref_ring = _Ring(keep)
            self._mic_rings = {i: _Ring(keep) for i in self._mic_rings}

    # -- modèles -------------------------------------------------------------

    def _model_for(self, lang: str) -> _Model:
        name = _MODEL_OF[lang]
        if name not in _CACHE:
            _CACHE[name] = _Model(name, self._threads)
        return _CACHE[name]

    def start(self):
        self.status = 'loading'
        try:
            self.model_loaded_from_cache = all(_MODEL_OF[l] in _CACHE for l in self.langs)
            self._models = {l: self._model_for(l) for l in self.langs}
            if len(self.langs) > 1:
                self._lid = _Lid()
        except Exception as e:
            self.status, self.error = 'error', str(e)
            raise
        if self._diarizer is not None:
            self._diarizer.warmup()
        self.status = 'ready'
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    # -- entrée audio : le thread de capture ne fait qu'empiler ----------------

    def feed_bytes(self, data: bytes):
        with self._ring_lock:
            super().feed_bytes(data)

    def _gate(self, idx: int, mono: np.ndarray, block_start: float, block_dur: float):
        x = self._res[idx].process(mono)
        if x.size:
            self._wait[idx].append(x)
            if sum(b.size for b in self._wait[idx]) >= _PUSH_S * _SR:
                self._send(idx)

    def _send(self, idx: int):
        if self._wait[idx]:
            self._q.put(('pcm', idx, np.concatenate(self._wait[idx])))
            self._wait[idx] = []

    def set_paused(self, flag: bool):
        flag = bool(flag)
        if flag == self._paused:
            return
        self._paused = flag
        if flag:                          # fige ce qui a été dit AVANT la pause
            self._residual = b''
            for idx in self._chan:
                self._send(idx)
                self._q.put(('cut', idx, None))

    # -- worker --------------------------------------------------------------

    def _run_worker(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            what, idx, x = item
            try:
                if what == 'pcm':
                    self._hear(idx, x)
                else:
                    self._cut(idx)
            except Exception as e:        # un canal en panne ne doit pas arrêter l'autre
                self.error = str(e)
                self._chan[idx].session = None

    def _hear(self, idx: int, x: np.ndarray):
        ch = self._chan[idx]
        if ch.session is None:
            ch.session = _Session(self._models[ch.lang], ch.lang, self._low_cpu)
            ch.base = ch.ring.end
        ch.ring.push(x)
        self._handle(idx, ch.session.push(x))
        if self._lid is not None and ch.ring.end - ch.lid_at >= _LID_EVERY_S * _SR:
            ch.lid_at = ch.ring.end
            lang, p = self._lid.detect(ch.ring.slice(ch.ring.end - int(_LID_WINDOW_S * _SR), ch.ring.end), self.langs)
            if lang and lang != ch.lang and p >= _LID_SURE:
                self._switch(idx, lang)

    def _switch(self, idx: int, lang: str):
        """Reprend dans `lang` depuis le dernier mot figé."""
        ch = self._chan[idx]
        ch.lang = lang
        start = max(ch.done, ch.base, ch.ring.start, ch.ring.end - int(_LID_WINDOW_S * _SR))
        ch.session = _Session(self._models[lang], lang, self._low_cpu)
        ch.base = start
        self._handle(idx, ch.session.push(ch.ring.slice(start, ch.ring.end)))

    def _cut(self, idx: int):
        ch = self._chan[idx]
        if ch.session is not None:
            events, ch.session = ch.session.finish(), None
            self._handle(idx, events)

    def _handle(self, idx: int, events: list):
        ch = self._chan[idx]
        base = ch.base / _SR
        partial = None
        for e in events:
            if e['type'] == 'commit' and e['words']:
                ch.done = ch.base + int(e['words'][-1]['end'] * _SR)
                for start, end, text in _segments(e['words']):
                    self._final(idx, base + start, base + end, text)
            elif e['type'] == 'partial':
                partial = e['open'] + e['tail']
        if partial is not None:            # le dernier seul compte ; vide → efface l'aperçu
            text = ''.join(('' if w.get('join') else ' ') + w['text'] for w in partial).strip()
            start, end = (partial[0]['start'], partial[-1]['end']) if partial else (0.0, 0.0)
            self._emit(idx, base + start, base + end, text, True)

    def _final(self, idx: int, start: float, end: float, text: str):
        if self._kind(idx) == 'input' and self.echo_gate:
            with self._ring_lock:
                probe = self._echo_probe(idx, start, int((end - start) * self.rate))
            if probe is not None and self._is_echo(*probe):
                return
        label = None
        if self._diarizer is not None and self._kind(idx) == 'output':
            spk = self._diarizer.assign(self._chan[idx].ring.slice(int(start * _SR), int(end * _SR)))
            if spk >= 0:
                label = f"{self.labels.get(idx, 'Système')} · P{spk + 1}"
        self._emit(idx, start, end, text, False, label=label, lang=self._chan[idx].lang)

    # -- arrêt ---------------------------------------------------------------

    def finalize(self):
        for idx, ec in self._cancellers.items():
            tail = ec.flush()
            if tail.size:
                self._gate(idx, tail, 0.0, 0.0)
        for idx in self._chan:
            self._send(idx)
            self._q.put(('cut', idx, None))
        self._q.put(None)
        if self._worker:
            self._worker.join(timeout=120)
        self._write_outputs()


def engine() -> str:
    """Moteur du live : LIVE_TRANSCRIBE_ENGINE = tinyasr (défaut) | whisper."""
    from whisper_common import _env_or_dotenv
    return (_env_or_dotenv('LIVE_TRANSCRIBE_ENGINE') or 'tinyasr').lower()
