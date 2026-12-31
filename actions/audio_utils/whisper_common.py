#!/usr/bin/env python3
"""
whisper_common.py — code Whisper partagé entre `transcribe_audio.py` (différé,
avec diarisation) et `live_transcribe.py` (live par canal).

Centralise ce qui était dupliqué : table des modèles, formatage SRT, choix
device/compute, chargement modèle (avec fallback OOM), et écriture SRT/MD.

Volontairement SANS import lourd au niveau module (torch / faster_whisper sont
importés paresseusement dans les fonctions) pour que l'import reste gratuit.
"""

import json
import os
import re
import subprocess

# Noms conviviaux → ids faster-whisper. large-v3 = meilleure qualité ;
# turbo = large-v3-turbo (plus rapide, qualité quasi identique).
MODEL_NAME_MAP = {
    'tiny': 'tiny', 'base': 'base', 'small': 'small', 'medium': 'medium',
    'large': 'large-v3', 'turbo': 'large-v3-turbo',
}


def _env_or_dotenv(key: str) -> str:
    """Valeur d'une clé via os.environ, sinon lue dans le .env projet (la TUI
    ne charge pas dotenv)."""
    val = os.environ.get(key)
    if val:
        return val.strip()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        with open(os.path.join(root, '.env'), encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith(key + '='):
                    return line.split('=', 1)[1].split('#')[0].strip()
    except OSError:
        pass
    return ''


def recommended_model(role: str = 'live') -> str:
    """
    Modèle Whisper **recommandé pour cette machine** (calculé par setup_env.py).
    role='live'       → temps réel (RTF<1, hôte réactif) : LIVE_TRANSCRIBE_MODEL
    role='transcribe' → différé/qualité (sans contrainte temps réel) : TRANSCRIBE_MODEL
    Sur GPU les deux sont identiques (turbo) ; sur CPU le live est plus léger.
    """
    if role == 'transcribe':
        return (_env_or_dotenv('TRANSCRIBE_MODEL')
                or _env_or_dotenv('LIVE_TRANSCRIBE_MODEL') or 'turbo')
    return _env_or_dotenv('LIVE_TRANSCRIBE_MODEL') or 'turbo'


# Phrases que Whisper "hallucine" typiquement sur du SILENCE / du bruit / un
# résidu d'écho faible (souvent en anglais, même sur de l'audio FR). On ne les
# jette QUE si le modèle a aussi "senti" du non-parole (no_speech_prob élevé) →
# on ne supprime pas une vraie occurrence prononcée franchement.
_HALLUCINATION_PHRASES = {
    'thank you', 'thank you.', 'thank you very much', 'thanks', 'thanks.',
    'thank you so much', 'thanks for watching', 'thanks for watching!',
    "i'll see you next time", 'see you next time', 'see you next time.',
    'see you in the next video', "you're welcome", 'bye', 'bye.', 'bye bye',
    "we'll be right back", "we'll be right back.", 'okay', 'ok', 'you',
    'so', 'yeah', 'mm-hmm', 'mmm', 'uh', 'um', 'hmm', 'oh', 'oh.',
    'please subscribe', 'like and subscribe', 'subscribe',
    'merci', "merci d'avoir regardé", 'au revoir', 'sous-titrage',
    "sous-titres réalisés par la communauté d'amara.org",
    'sous-titres réalisés para la communauté d\'amara.org',
}


# Phrases qui, SEULES, sont quasi toujours des hallucinations Whisper (jamais du
# vrai contenu dans une réunion) → jetées même en 1ʳᵉ occurrence, sans condition.
# On y met les « tics » de sous-titres YouTube, PAS les acquiescements ambigus
# (« okay », « oui », « so »… restent dans le blocklist souple, conditionnel).
_STRONG_HALLUCINATION_PHRASES = {
    'you', 'thank you', 'thank you.', 'thank you very much', 'thank you so much',
    'thanks for watching', 'thanks for watching!', "i'll see you next time",
    'see you next time', 'see you next time.', 'see you in the next video',
    "we'll be right back", "we'll be right back.", 'we will be right back',
    'we will be right back.', 'please subscribe',
    'like and subscribe', 'subscribe', "merci d'avoir regardé",
    "sous-titres réalisés par la communauté d'amara.org",
}


# Mots-outils / interjections qui, SEULS (segment d'un seul mot), ne sont JAMAIS
# un énoncé réel : ce sont des hallucinations typiques de Whisper sur du bruit
# (frappes clavier, clics). Jetés inconditionnellement. On n'y met PAS les
# acquiescements ambigus (« okay », « yeah », « bye » → blocklist souple).
_FILLER_SINGLE_WORDS = {
    'and', 'the', 'a', 'an', 'of', 'to', 'in', 'on', 'at', 'is', 'it', 'i',
    'so', 'but', 'or', 'as', 'we', 'he', 'she', 'they', 'that', 'this',
    'uh', 'um', 'hmm', 'mm', 'mmm', 'eh', 'ah', 'er', 'hm', 'huh',
    'et', 'le', 'la', 'les', 'de', 'des', 'un', 'une', 'je', 'euh',
}


def is_hallucination(text: str, avg_logprob: float = 0.0,
                     no_speech_prob: float = 0.0) -> bool:
    """Heuristique anti-hallucination Whisper (silence / bruit / résidu d'écho).
    Vrai = segment à jeter. Conservateur : les phrases AMBIGUËS ne tombent que si
    la confiance « parole » est faible (ou la confiance globale très basse) ; les
    tics de sous-titres et les mots-outils isolés tombent inconditionnellement."""
    t = (text or '').strip()
    if not t:
        return True
    low = t.lower().strip(' .!?,…"\'')
    if low in _STRONG_HALLUCINATION_PHRASES:             # tic de sous-titres → toujours faux
        return True
    if low in _FILLER_SINGLE_WORDS:                      # mot-outil isolé → bruit
        return True
    if avg_logprob is not None and avg_logprob < -1.2:   # quasi toujours du bruit inventé
        return True
    if low in _HALLUCINATION_PHRASES and (no_speech_prob or 0.0) > 0.4:
        return True
    return False


def _norm_phrase(t: str) -> str:
    """Normalise pour comparer deux énoncés (minuscules, alphanum + espaces)."""
    return ' '.join(''.join(c for c in (t or '').lower()
                            if c.isalnum() or c.isspace()).split())


def is_echo_duplicate(text: str, label: str, start: float, recent: list,
                      window: float = 4.0, cross: float = 2.5,
                      max_words: int = 4) -> bool:
    """True si `text` (COURT) duplique un énoncé récent → répétition d'un même
    canal ou écho quasi-simultané de l'autre canal (« Thank you » sur Moi ET
    Système à la même seconde). On ne police QUE les phrases courtes (≤ max_words)
    — les phrases longues uniques sont de la vraie parole. `recent` = liste de
    (start, label, norm) tenue à jour par l'appelant (live ET différé)."""
    norm = _norm_phrase(text)
    if not norm or len(norm.split()) > max_words:
        return False
    for ts, lab, n in recent:
        if abs(start - ts) <= window and n == norm:
            if lab == label:               # même canal, répété → hallucination
                return True
            if abs(start - ts) <= cross:   # autre canal, quasi simultané → écho
                return True
    return False


def channel_labels(sources: list) -> dict:
    """source_index → libellé locuteur. micro → 'Moi', sortie → 'Système'.
    `sources` = liste de dicts avec au moins {'index', 'kind'} (cf. channel_map).
    Partagé entre live_transcribe.py (live) et transcribe_channels.py (différé)
    pour que l'attribution par canal soit STRICTEMENT identique des deux côtés."""
    labels, n_in, n_out = {}, 0, 0
    for s in sources:
        if s['kind'] == 'input':
            n_in += 1
            labels[s['index']] = 'Moi' if n_in == 1 else f'Moi {n_in}'
        else:
            n_out += 1
            labels[s['index']] = 'Système' if n_out == 1 else f'Système {n_out}'
    return labels


CHANNELS_TAG = 'ATELIER_CHANNELS'     # étiquette du fichier audio : « micro:Moi;sortie:Système », un nom par canal


def channels_tag(sources: list) -> str:
    """Rôle de chaque canal du fichier, à écrire dans le fichier lui-même (cf. channel_map)."""
    labels, out = channel_labels(sources), []
    for s in sorted(sources, key=lambda s: s['channel_start']):
        role = 'micro' if s['kind'] == 'input' else 'sortie'
        out += [f"{role}:{labels[s['index']]}"] * (int(s['channel_end']) - int(s['channel_start']))
    return ';'.join(out)


def sources_from_tag(path: str) -> tuple[list, int]:
    """(sources, nombre de canaux annoncés) d'après l'étiquette du fichier ; ([], 0) si absente ou illisible."""
    try:
        info = json.loads(subprocess.run(
            ['ffprobe', '-v', 'error', '-of', 'json', '-show_entries', 'format_tags:stream_tags', path],
            capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return [], 0
    tags = [info.get('format', {}).get('tags') or {}] + [s.get('tags') or {} for s in info.get('streams', [])]
    text = next((v for t in tags for k, v in t.items() if k.upper() == CHANNELS_TAG), '')
    parts = text.split(';') if text else []
    out = []
    for i, p in enumerate(parts):
        role, _, name = p.partition(':')
        if role not in ('micro', 'sortie') or not name:
            return [], 0
        if out and out[-1]['name'] == name:
            out[-1]['channel_end'] = i + 1
        else:
            out.append({'index': len(out), 'kind': 'input' if role == 'micro' else 'output', 'name': name,
                        'channel_start': i, 'channel_end': i + 1})
    return out, len(parts)


def format_srt_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def _cuda_available() -> bool:
    """True si un GPU CUDA est dispo. Tolère l'absence de torch (faster-whisper
    repose sur CTranslate2, pas torch) → device='cpu' sans planter."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _cuda_empty():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def resolve_device_compute(device: str = '', compute: str = '') -> tuple[str, str]:
    """(device, compute_type) — autodétecte si non fourni (sans dépendre de torch)."""
    device = device or ('cuda' if _cuda_available() else 'cpu')
    compute = compute or ('float16' if device == 'cuda' else 'int8')
    return device, compute


def make_whisper_model(model_name: str, device: str, compute_type: str,
                       download_root: str | None = None, cpu_threads: int = 0):
    """Construit un WhisperModel (mappe le nom convivial). Import paresseux.
    cpu_threads>0 limite les threads CPU (garde l'hôte réactif en live)."""
    from faster_whisper import WhisperModel
    mapped = MODEL_NAME_MAP.get(model_name, model_name)
    kw = {}
    if download_root:
        kw['download_root'] = download_root
    if cpu_threads and device == 'cpu':
        kw['cpu_threads'] = int(cpu_threads)
    return WhisperModel(mapped, device=device, compute_type=compute_type, **kw)


def load_whisper_model(model_name: str, device: str = '', compute_type: str = '',
                       fallback_order: list | None = None,
                       download_root: str | None = None, cpu_threads: int = 0):
    """
    Charge un modèle avec **fallback OOM** vers des modèles plus légers.
    Renvoie (model, used_name, device, compute_type). Lève RuntimeError si échec.
    """
    device, compute_type = resolve_device_compute(device, compute_type)
    order = [model_name] + [m for m in (fallback_order
             or ['turbo', 'medium', 'small', 'base', 'tiny']) if m != model_name]
    last = None
    for name in order:
        try:
            _cuda_empty()
            model = make_whisper_model(name, device, compute_type, download_root, cpu_threads)
            return model, name, device, compute_type
        except Exception as e:                     # OOM ou autre → plus léger
            last = e
            _cuda_empty()
    raise RuntimeError(f'aucun modèle Whisper chargeable: {last}')


# ---------------------------------------------------------------------------
# Écriture des sorties — segments = [{start, end, label, text}]
# (label peut être '' ; les segments sont triés par start)
# ---------------------------------------------------------------------------

def write_srt(path: str, segments: list):
    segs = sorted(segments, key=lambda r: r['start'])
    with open(path, 'w', encoding='utf-8') as f:
        for i, r in enumerate(segs, 1):
            lab = (r.get('label') or '').strip()
            text = (f'{lab}: ' if lab else '') + r['text'].strip()
            f.write(f'{i}\n{format_srt_time(r["start"])} --> '
                    f'{format_srt_time(r["end"])}\n{text}\n\n')


def _clock(seconds: float) -> str:
    s = max(0, int(seconds))
    return f'{s // 3600}:{s // 60 % 60:02}:{s % 60:02}'


def _comment(**fields) -> str:
    """Commentaire HTML `<!-- clé=valeur … -->` : invisible une fois le Markdown affiché, lisible par
    un script ou une IA. « -- » y est interdit par HTML ; une valeur ne contient donc jamais deux tirets."""
    body = ' '.join(f'{k}={re.sub("-{2,}", "-", str(v)).replace(" ", "_")}' for k, v in fields.items() if v not in (None, ''))
    return f'<!-- {body} -->'


_BLOCK_S = 60.0         # avec `meta`, une longue prise de parole est redatée au moins toutes les N s


def write_md(path: str, segments: list, title: str = 'Transcription', meta: dict | None = None):
    """Markdown : blocs `**Label**: …`, fusion des labels consécutifs. Sans `meta`, aucun timing.
    Avec `meta` (transcription live) : un commentaire d'en-tête (moteur, date…), puis un par bloc
    (début, fin, langue, voix) ; un changement de langue commence un nouveau bloc."""
    segs = sorted(segments, key=lambda r: r['start'])
    groups, cur = [], None
    for r in segs:
        lab = (r.get('label') or '').strip()
        txt = r['text'].strip()
        if not txt:
            continue
        lang = r.get('lang') if meta is not None else None
        if (cur and cur['label'] == lab and cur['lang'] == lang
                and (meta is None or r['end'] - cur['start'] <= _BLOCK_S)):
            cur['text'].append(txt)
            cur['end'] = max(cur['end'], r['end'])
        else:
            if cur:
                groups.append(cur)
            cur = {'label': lab, 'text': [txt], 'lang': lang, 'start': r['start'], 'end': r['end']}
    if cur:
        groups.append(cur)
    lines = [(f'**{g["label"]}**: ' if g['label'] else '') + ' '.join(g['text'])
             for g in groups]
    head = ''
    if meta is not None:
        lines = [_comment(debut=_clock(g['start']), fin=_clock(g['end']), langue=g['lang'], voix=g['label']) + '\n' + line
                 for g, line in zip(groups, lines)]
        langs = {}
        for r in segs:
            if r.get('lang'):
                langs[r['lang']] = langs.get(r['lang'], 0.0) + r['end'] - r['start']
        head = _comment(**meta, langues=','.join(sorted(langs, key=langs.get, reverse=True)),
                        voix=','.join(dict.fromkeys(g['label'].replace(',', ' ') for g in groups if g['label']))) + '\n\n'
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {title}\n\n' + head + '\n\n'.join(lines) + ('\n' if lines else ''))
