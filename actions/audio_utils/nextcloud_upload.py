"""
Upload direct d'un enregistrement vers Nextcloud (WebDAV) — fin de « Record audio ».

Dépose `<base>.channels.json` PUIS `<base>.<ext>` dans un dossier Nextcloud (ex. le dossier
surveillé par une chaîne de transcription). Ordre volontaire : un watcher qui réagit à
l'arrivée de l'audio trouve son sidecar déjà présent (attribution Moi/Système exacte).
Seuls l'audio et son sidecar partent : un `.md` de même nom ferait croire au traitement
aval que le fichier est déjà transcrit.

Stdlib uniquement (urllib) : pas de dépendance ajoutée. Upload en flux (pas de chargement
en mémoire), date de modification préservée (`X-OC-Mtime`), jamais d'écrasement (suffixe
`-2`, `-3`… si le nom existe déjà côté serveur).

Config (.env ou environnement) :
  NEXTCLOUD_URL            https://cloud.example.com
  NEXTCLOUD_USER           identifiant de connexion
  NEXTCLOUD_APP_PASSWORD   mot de passe d'application (Paramètres → Sécurité)
  RECORD_UPLOAD_TARGETS    « Libellé=/chemin;Libellé 2=/autre/chemin » (1er = défaut)
  RECORD_UPLOAD            ask (défaut si configuré) | auto (1ʳᵉ cible sans question) | off
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from urllib.parse import quote

from whisper_common import _env_or_dotenv

_TIMEOUT = 60


def _cfg(key: str) -> str:
    return _env_or_dotenv(key)


def targets() -> list[tuple[str, str]]:
    """[(libellé, chemin distant)] depuis RECORD_UPLOAD_TARGETS (chemin normalisé « /…/ »)."""
    out = []
    for part in _cfg('RECORD_UPLOAD_TARGETS').split(';'):
        if '=' not in part:
            continue
        label, path = (s.strip() for s in part.split('=', 1))
        if label and path:
            out.append((label, '/' + path.strip('/') + '/'))
    return out


def mode() -> str:
    """'off' si non configuré ; sinon RECORD_UPLOAD (ask|auto|off), défaut 'ask'."""
    if not (_cfg('NEXTCLOUD_URL') and _cfg('NEXTCLOUD_USER')
            and _cfg('NEXTCLOUD_APP_PASSWORD') and targets()):
        return 'off'
    m = (_cfg('RECORD_UPLOAD') or 'ask').lower()
    return m if m in ('ask', 'auto', 'off') else 'ask'


class _Dav:
    def __init__(self):
        self.base = (_cfg('NEXTCLOUD_URL').rstrip('/') + '/remote.php/dav/files/'
                     + quote(_cfg('NEXTCLOUD_USER'), safe=''))
        tok = f"{_cfg('NEXTCLOUD_USER')}:{_cfg('NEXTCLOUD_APP_PASSWORD')}"
        self.auth = 'Basic ' + base64.b64encode(tok.encode()).decode()

    def url(self, remote: str) -> str:
        return self.base + quote(remote, safe='/')

    def req(self, method: str, remote: str, data=None, headers=None) -> int:
        r = urllib.request.Request(self.url(remote), data=data, method=method,
                                   headers={'Authorization': self.auth, **(headers or {})})
        try:
            with urllib.request.urlopen(r, timeout=_TIMEOUT) as resp:
                return resp.status
        except urllib.error.HTTPError as e:
            return e.code

    def exists(self, remote: str) -> bool:
        code = self.req('PROPFIND', remote, headers={'Depth': '0'})
        if code in (401, 403):
            raise RuntimeError(f'authentification Nextcloud refusée (HTTP {code}) — '
                               'vérifier NEXTCLOUD_USER / NEXTCLOUD_APP_PASSWORD')
        return code == 207

    def put(self, local: str, remote: str) -> None:
        size = os.path.getsize(local)
        with open(local, 'rb') as f:
            code = self.req('PUT', remote, data=f, headers={
                'Content-Length': str(size),
                'Content-Type': 'application/octet-stream',
                'X-OC-Mtime': str(int(os.path.getmtime(local))),
            })
        if code not in (200, 201, 204):
            raise RuntimeError(f'PUT {remote} → HTTP {code}')


def upload_recording(audio_path: str, remote_dir: str) -> str:
    """Envoie sidecar puis audio dans `remote_dir`. Renvoie le chemin distant de l'audio.
    Lève RuntimeError (message lisible) en cas d'échec."""
    dav = _Dav()
    try:
        if not dav.exists(remote_dir):
            raise RuntimeError(f'dossier distant introuvable : {remote_dir}')
        stem, ext = os.path.splitext(os.path.basename(audio_path))
        side_local = os.path.splitext(audio_path)[0] + '.channels.json'

        # Nom libre côté serveur (audio ET sidecar), sans jamais écraser.
        base, n = stem, 1
        while dav.exists(remote_dir + base + ext) or dav.exists(remote_dir + base + '.channels.json'):
            n += 1
            base = f'{stem}-{n}'

        if os.path.exists(side_local):
            dav.put(side_local, remote_dir + base + '.channels.json')
        dav.put(audio_path, remote_dir + base + ext)
        return remote_dir + base + ext
    except urllib.error.URLError as e:
        raise RuntimeError(f'Nextcloud injoignable : {e.reason}') from e


if __name__ == '__main__':          # test manuel : python3 nextcloud_upload.py <audio> [cible]
    import sys
    tg = targets()
    print(json.dumps({'mode': mode(), 'targets': tg}, ensure_ascii=False))
    if len(sys.argv) > 1 and tg:
        dest = sys.argv[2] if len(sys.argv) > 2 else tg[0][1]
        print(upload_recording(sys.argv[1], dest))
