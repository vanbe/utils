#!/usr/bin/env python3
"""Détection de doublons d'images.

**Passe 1 — EXACT (implémentée ici)** : fichiers *byte-identiques* via SHA-256.
Zéro faux positif (2 hash égaux ⇒ même fichier). Aucune dépendance externe
(stdlib uniquement) → ne nécessite pas de rebuild de l'image utils.

**Passe 2 — perceptuel** (`--method perceptual`) : near-duplicates (mêmes photos
ré-encodées / redimensionnées) via `imagehash` (regroupement par distance de
Hamming ≤ `--threshold`). ⚠️ faux positifs possibles → chaque groupe porte
`decision: 'pending'` (à valider via revue humaine, jamais supprimer en aveugle).
Nécessite `imagehash` + Pillow dans l'environnement (image utils).

Algorithme exact (efficace, pas de O(n²)) :
  1. parcours récursif, collecte (chemin, taille) des images ;
  2. pré-filtre par **taille** : un fichier dont la taille est unique ne peut pas
     avoir de doublon → on ne le hashe même pas (gros gain d'I/O) ;
  3. SHA-256 (en threads, I/O-bound) des seuls candidats (taille partagée) ;
  4. regroupement par hash ; un groupe de ≥2 chemins = doublons.

**Plusieurs racines** : `image_dedup.py <racine1> <racine2> … [--base <dir>]` — les chemins
du rapport sont relatifs à la base commune (défaut = ancêtre commun), p. ex. pour couvrir
à la fois une collection classée et un dossier de tri.

**Relances incrémentales (perceptuel)** :
  - `--cache <fichier>` : empreintes mémorisées `{chemin → size, mtime, hash}` ; seules les
    images nouvelles / modifiées sont re-décodées (1ᵉʳ run lourd, suivants ~gratuits).
  - `--merge` : fusionne avec le JSON de sortie existant au lieu de l'écraser. Les groupes
    déjà tranchés (`reviewed` / `kept_all` / `skipped`) sont conservés tels quels, et un
    groupe recalculé dont **toutes** les images ont déjà été jugées ensemble n'est pas
    reproposé : seuls reviennent en `pending` les groupes contenant une image nouvelle.
    Les images sont identifiées par leur **contenu** (SHA-256), pas par leur chemin : une
    image gardée puis déplacée (classée) reste reconnue comme déjà jugée.
  - `--auto-move-exact <dossier>` : dans les groupes en attente, les fichiers au contenu
    **strictement identique** (SHA-256 recalculé juste avant) ne demandent aucun jugement :
    on en garde un — celui de la 1ʳᵉ racine listée, puis le chemin le plus court — et les
    autres sont **déplacés** (jamais supprimés) dans le dossier. Un groupe réduit à une
    image est clos (`decision: auto_exact`) ; sinon il reste à revoir, allégé.

CLI (appelée par un DAG via DockerOperator) :
    python image_dedup.py <racine> [<racine2> …] [--base dir] [-o sortie.json] [--workers N]
                          [--method perceptual] [--cache hashes.json] [--merge]
→ écrit un JSON des groupes de chemins **relatifs** identiques, par défaut à la
  racine des photos (`<racine>/duplicates.json`).
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

# Extensions considérées comme « photo » (images + RAW). Le hash exact marche sur
# n'importe quel fichier, mais on cible les photos pour ne pas hasher du bruit.
IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tif', '.tiff', '.webp',
    '.heic', '.heif',
    '.rw2', '.dng', '.cr2', '.cr3', '.nef', '.arw', '.orf', '.raf', '.raw',
}


def file_sha256(path, chunk_size=1 << 20):
    """SHA-256 du contenu brut du fichier (par blocs ; aucun décodage image)."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            h.update(chunk)
    return h.hexdigest()


def are_identical(path_a, path_b):
    """Vrai si les 2 fichiers sont *byte-identiques* (exact).

    Primitive « est-ce que A et B sont identiques » demandée. Pré-filtre par
    taille (rapide) avant de hasher. Pour comparer une *collection* entière,
    préférer `find_exact_duplicates` (O(n), pas O(n²))."""
    try:
        if os.path.getsize(path_a) != os.path.getsize(path_b):
            return False
    except OSError:
        return False
    if os.path.abspath(path_a) == os.path.abspath(path_b):
        return True
    return file_sha256(path_a) == file_sha256(path_b)


def _roots_and_base(root, base=None):
    """`root` = chemin ou liste de chemins → (racines absolues, base des chemins relatifs)."""
    roots = [os.path.abspath(r) for r in ([root] if isinstance(root, str) else root)]
    if base:
        return roots, os.path.abspath(base)
    return roots, (roots[0] if len(roots) == 1 else os.path.commonpath(roots))


def _rel(path, base):
    return os.path.relpath(path, base).replace(os.sep, '/')


def _iter_images(root, extensions):
    for r in ([root] if isinstance(root, str) else root):
        yield from _iter_one(r, extensions)


def _iter_one(root, extensions):
    for dirpath, _dirs, filenames in os.walk(root):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in extensions:
                yield os.path.join(dirpath, name)


def find_exact_duplicates(root, extensions=IMAGE_EXTENSIONS, workers=8, base=None):
    """Renvoie la liste des groupes de doublons exacts sous `root`.

    Chaque groupe : {'hash': <sha256>, 'size': <octets>, 'paths': [rel, ...]}
    (≥2 chemins relatifs, triés)."""
    roots, root = _roots_and_base(root, base)

    # 1) collecte (path, size)
    by_size = {}
    for path in _iter_images(roots, extensions):
        try:
            by_size.setdefault(os.path.getsize(path), []).append(path)
        except OSError:
            continue

    # 2) seuls les fichiers à taille partagée peuvent être des doublons
    candidates = [p for paths in by_size.values() if len(paths) > 1 for p in paths]

    # 3) hash des candidats (I/O-bound → threads)
    def _h(p):
        try:
            return p, file_sha256(p)
        except OSError:
            return p, None

    hashes = {}
    if candidates:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for p, hx in ex.map(_h, candidates):
                if hx:
                    hashes[p] = hx

    # 4) regroupement par hash
    by_hash = {}
    for p, hx in hashes.items():
        by_hash.setdefault(hx, []).append(p)

    groups = []
    for hx, paths in by_hash.items():
        if len(paths) > 1:
            groups.append({
                'hash': hx,
                'size': os.path.getsize(paths[0]),
                'paths': sorted(_rel(p, root) for p in paths),
            })
    groups.sort(key=lambda g: g['paths'][0])
    return groups


def _hash_to_int(h):
    """imagehash (matrice booléenne N×N) -> entier, pour banding + popcount."""
    v = 0
    for b in h.hash.flatten():
        v = (v << 1) | int(bool(b))
    return v


def find_perceptual_duplicates(root, hash_method='dhash', threshold=5,
                               extensions=IMAGE_EXTENSIONS, workers=8, cache=None,
                               base=None):
    """Groupes de *near-duplicates* par perceptual hash (imagehash).

    Détecte les mêmes photos ré-encodées / redimensionnées / EXIF modifiées — que
    l'exact rate. ⚠️ Peut produire des FAUX POSITIFS → groupes à **valider** (champ
    `decision: 'pending'`), jamais à supprimer en aveugle. Regroupe par distance de
    Hamming ≤ `threshold` (0 = empreinte identique). Nécessite `imagehash` + Pillow."""
    try:
        import imagehash
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(
            f"Le mode perceptuel nécessite 'imagehash' + 'Pillow' (absent : {e}). "
            "Les ajouter à l'image utils (rebuild).")

    hashfn = {
        'ahash': imagehash.average_hash, 'phash': imagehash.phash,
        'dhash': imagehash.dhash,        'whash': imagehash.whash,
    }.get(hash_method)
    if hashfn is None:
        raise ValueError(f"hash perceptuel inconnu : {hash_method!r}")

    roots, root = _roots_and_base(root, base)
    paths = list(_iter_images(roots, extensions))

    def _h(p):
        # une seule lecture : SHA-256 du contenu (identité stable si l'image est déplacée)
        # + empreinte perceptuelle
        try:
            with open(p, 'rb') as f:
                raw = f.read()
            with Image.open(io.BytesIO(raw)) as im:
                return p, (hashfn(im), hashlib.sha256(raw).hexdigest())
        except Exception:
            return p, None

    # Cache optionnel (dict muté en place) : {rel → {size, mtime, hash}} pour CET algo.
    # Une entrée n'est réutilisée que si taille + mtime sont inchangés.
    hashes = {}  # path -> imagehash
    shas = {}    # path -> sha256 du contenu
    stats, to_hash = {}, []
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            continue
        rel = _rel(p, root)
        stats[p] = (rel, st.st_size, int(st.st_mtime))
        c = cache.get(rel) if cache is not None else None
        if (c and c.get('size') == st.st_size and c.get('mtime') == int(st.st_mtime)
                and c.get('hash') and c.get('sha256')):
            hashes[p] = imagehash.hex_to_hash(c['hash'])
            shas[p] = c['sha256']
        else:
            to_hash.append(p)
    if cache is not None:
        print(f"[perceptual] {len(paths)} images, {len(hashes)} en cache, {len(to_hash)} à calculer")
    if to_hash:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for p, r in ex.map(_h, to_hash):
                if r is not None:
                    hashes[p], shas[p] = r
    if cache is not None:
        cache.clear()   # purge des fichiers disparus (déplacés / supprimés)
        for p, h in hashes.items():
            rel, size, mtime = stats[p]
            cache[rel] = {'size': size, 'mtime': mtime, 'hash': str(h), 'sha256': shas[p]}

    # Union-find sur les empreintes DISTINCTES (bien moins nombreuses que les images).
    distinct = {str(h): h for h in hashes.values()}
    keys = list(distinct)
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if threshold > 0 and len(keys) > 1:
        # Multi-Index Hashing : K = threshold+1 bandes. Deux empreintes à distance
        # de Hamming ≤ threshold partagent forcément ≥1 bande identique (pigeonhole)
        # → on ne compare en plein (popcount) que les candidats partageant une bande.
        # O(n) en pratique (vs O(n²) ou BK-tree lent sur données uniformes).
        nbits = int(distinct[keys[0]].hash.size)
        ints = {k: _hash_to_int(distinct[k]) for k in keys}
        K = threshold + 1
        bounds = [round(nbits * i / K) for i in range(K + 1)]
        for bi in range(K):
            lo, hi = bounds[bi], bounds[bi + 1]
            if hi <= lo:
                continue
            shift = nbits - hi
            mask = (1 << (hi - lo)) - 1
            table = {}
            for k in keys:
                table.setdefault((ints[k] >> shift) & mask, []).append(k)
            for bucket in table.values():
                for i in range(len(bucket)):
                    ki = bucket[i]
                    for j in range(i + 1, len(bucket)):
                        kj = bucket[j]
                        ra, rb = find(ki), find(kj)
                        if ra != rb and (ints[ki] ^ ints[kj]).bit_count() <= threshold:
                            parent[ra] = rb

    clusters = {}
    for p, h in hashes.items():
        clusters.setdefault(find(str(h)), []).append(p)

    groups = []
    for members in clusters.values():
        if len(members) > 1:
            rels = sorted(_rel(p, root) for p in members)
            gid = hashlib.sha1('\n'.join(rels).encode('utf-8')).hexdigest()[:12]
            groups.append({
                'id':        gid,         # id stable (hash des chemins) pour la revue
                'method':    hash_method,
                'threshold': threshold,
                'paths':     rels,
                'sha256':    {_rel(p, root): shas[p] for p in members},  # identité contenu
                'decision':  'pending',   # à valider (anti faux-positif)
            })
    groups.sort(key=lambda g: g['paths'][0])
    return groups


def build_report(root, method='exact', hash_method='dhash', threshold=5, workers=8,
                 cache=None, base=None):
    """Rapport JSON-able : méta + groupes de doublons (exact ou perceptuel)."""
    if method == 'perceptual':
        groups = find_perceptual_duplicates(root, hash_method=hash_method,
                                            threshold=threshold, workers=workers,
                                            cache=cache, base=base)
        method_label = f'perceptual:{hash_method}'
    else:
        groups = find_exact_duplicates(root, workers=workers, base=base)
        method_label = 'sha256'
    report = {
        'method': method_label,
        'root': _roots_and_base(root, base)[1],
        'roots': _roots_and_base(root, base)[0],
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'group_count': len(groups),
        'redundant_files': sum(len(g['paths']) - 1 for g in groups),
        'groups': groups,
    }
    if method == 'perceptual':
        report['threshold'] = threshold
    return report


DECIDED = ('reviewed', 'kept_all', 'skipped', 'auto_exact')


def move_to_dir(src, dest_dir):
    """Déplace `src` dans `dest_dir` sans jamais écraser (suffixe -2, -3…). Renvoie la cible."""
    os.makedirs(dest_dir, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(src))
    dst, i = os.path.join(dest_dir, stem + ext), 2
    while os.path.exists(dst):
        dst, i = os.path.join(dest_dir, f"{stem}-{i}{ext}"), i + 1
    shutil.move(src, dst)
    return dst


def auto_move_exact(report, dest_dir, dry_run=False):
    """Groupes `pending` : déplace les copies byte-identiques (voir --auto-move-exact).
    Modifie `report` en place ; renvoie (fichiers déplacés, groupes clos)."""
    base = report['root']
    rel_roots = [_rel(r, base) for r in report.get('roots') or [base]]

    def rank(rel):
        for i, rr in enumerate(rel_roots):
            if rr == '.' or rel == rr or rel.startswith(rr + '/'):
                return i
        return len(rel_roots)

    moved, closed = 0, 0
    for g in report['groups']:
        if g.get('decision') != 'pending':
            continue
        shas = g.get('sha256', {})
        by_sha = {}
        for rel in g['paths']:
            if shas.get(rel):
                by_sha.setdefault(shas[rel], []).append(rel)
        auto = []
        for sha, rels in by_sha.items():
            if len(rels) < 2:
                continue
            rels.sort(key=lambda r: (rank(r), len(r), r))
            keep_abs = os.path.join(base, rels[0])
            try:
                if file_sha256(keep_abs) != sha:      # cache périmé → on ne touche à rien
                    continue
                keep_size = os.path.getsize(keep_abs)
            except OSError:
                continue
            for rel in rels[1:]:
                src = os.path.join(base, rel)
                try:
                    if os.path.getsize(src) != keep_size or file_sha256(src) != sha:
                        continue
                    if not dry_run:
                        move_to_dir(src, dest_dir)
                except OSError as e:
                    print(f"[auto-exact] échec {rel} : {e}")
                    continue
                auto.append(rel)
        if not auto:
            continue
        moved += len(auto)
        g['auto_moved_exact'] = sorted(auto)
        g['paths'] = [r for r in g['paths'] if r not in auto]
        if len(g['paths']) < 2:
            g['decision'] = 'auto_exact'
            g['kept'] = list(g['paths'])
            closed += 1
    pending = [g for g in report['groups'] if g.get('decision') == 'pending']
    report.update(pending_count=len(pending),
                  redundant_files=sum(len(g['paths']) - 1 for g in pending))
    print(f"[auto-exact] {moved} copie(s) identique(s) déplacée(s){' (simulation)' if dry_run else ''}"
          f", {closed} groupe(s) clos, {len(pending)} en attente")
    return moved, closed


def _rebase_paths(group, prefix):
    """Préfixe tous les chemins d'un groupe (ancien rapport à racine plus profonde)."""
    j = lambda r: f"{prefix}/{r}"
    g = dict(group)
    for k in ('paths', 'kept', 'moved_to_doublons'):
        if k in g:
            g[k] = [j(r) for r in g[k]]
    if 'sha256' in g:
        g['sha256'] = {j(r): v for r, v in g['sha256'].items()}
    return g


def merge_decisions(report, previous, cache=None):
    """Fusionne un rapport perceptuel recalculé avec le précédent (décisions de revue).

    - les groupes déjà tranchés du précédent sont conservés (historique) ;
    - un groupe recalculé dont toutes les images (par CONTENU, SHA-256) figuraient déjà
      dans UN même groupe tranché est écarté (déjà jugé), même si elles ont été déplacées ;
    - les autres (≥1 image nouvelle, ou regroupement inédit) sont `pending`.
    Si le précédent avait une racine plus profonde (p. ex. un seul sous-dossier), ses
    chemins sont rebasés. Les SHA-256 manquants d'un groupe tranché sont complétés depuis
    `cache` (chemin, sinon nom de fichier s'il est unique) puis mémorisés dans le groupe."""
    previous = previous or {}
    prev_groups = previous.get('groups', [])
    new_root, old_root = report.get('root'), previous.get('root')
    if old_root and new_root and os.path.abspath(old_root) != os.path.abspath(new_root):
        prefix = os.path.relpath(old_root, new_root).replace(os.sep, '/')
        if prefix.startswith('..'):
            raise ValueError(f"racine précédente {old_root} hors de {new_root} : fusion impossible")
        prev_groups = [_rebase_paths(g, prefix) for g in prev_groups]
        print(f"[merge] chemins précédents rebasés sous « {prefix}/ »")

    # chemin → sha (cache + groupes recalculés), et nom de fichier → sha si unique
    by_rel = {r: e['sha256'] for r, e in (cache or {}).items() if e.get('sha256')}
    for g in report['groups']:
        by_rel.update(g.get('sha256', {}))
    by_name, dup_names = {}, set()
    for r, sha in by_rel.items():
        n = r.rsplit('/', 1)[-1]
        if n in by_name and by_name[n] != sha:
            dup_names.add(n)
        by_name[n] = sha

    decided = [dict(g) for g in prev_groups if g.get('decision') in DECIDED]
    by_sha = {}
    for i, g in enumerate(decided):
        known = dict(g.get('sha256', {}))
        for r in g['paths']:
            if r not in known:
                n = r.rsplit('/', 1)[-1]
                sha = by_rel.get(r) or (by_name.get(n) if n not in dup_names else None)
                if sha:
                    known[r] = sha
        g['sha256'] = known
        for sha in set(known.values()):
            by_sha.setdefault(sha, []).append(i)

    fresh, dropped = [], 0
    for g in report['groups']:
        content = {g.get('sha256', {}).get(r) for r in g['paths']}
        judged = None not in content and any(
            content <= set(decided[i]['sha256'].values())
            for sha in content for i in by_sha.get(sha, []))
        if judged:
            dropped += 1
        else:
            fresh.append(g)
    groups = sorted(fresh + decided, key=lambda g: g['paths'][0])
    pending = [g for g in groups if g.get('decision') == 'pending']
    out = dict(report)
    out.update(groups=groups, group_count=len(groups),
               pending_count=len(pending),
               redundant_files=sum(len(g['paths']) - 1 for g in pending))
    print(f"[merge] {len(decided)} groupe(s) déjà tranché(s) conservé(s), "
          f"{dropped} recalculé(s) déjà jugé(s) écarté(s), {len(pending)} en attente")
    return out


def write_json_atomic(out, data, attempts=6, delay=10.0, indent=1):
    """Écrit `data` dans un fichier temporaire du même dossier puis le substitue (os.replace) :
    jamais de JSON tronqué. Sur un partage CIFS, un fichier verrouillé par un autre client
    (synchro cloud, explorateur…) → EBUSY/EACCES passager : on réessaie."""
    import errno
    import time
    tmp = f"{out}.tmp-{os.getpid()}"
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    for i in range(attempts):
        try:
            os.replace(tmp, out)
            return
        except OSError as e:
            if e.errno not in (errno.EBUSY, errno.EACCES, errno.EPERM) or i == attempts - 1:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
            print(f"{out} verrouillé ({e.strerror}), nouvel essai dans {delay:.0f} s…")
            time.sleep(delay)


def _load_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser(
        description="Doublons d'images → JSON des groupes de chemins relatifs.")
    ap.add_argument('roots', nargs='+', metavar='root',
                    help='Dossier(s) racine des photos (parcours récursif)')
    ap.add_argument('--base', help='Base des chemins relatifs (défaut : ancêtre commun des racines)')
    ap.add_argument('-o', '--output',
                    help='Chemin du JSON de sortie (défaut: <base>/duplicates.json)')
    ap.add_argument('--method', choices=['exact', 'perceptual'], default='exact',
                    help='exact = SHA-256 (0 faux positif) ; perceptual = near-duplicates '
                         '(imagehash, à valider). Défaut: exact.')
    ap.add_argument('--phash', choices=['ahash', 'phash', 'dhash', 'whash'], default='dhash',
                    help='Algo perceptuel (défaut dhash). Ignoré si --method exact.')
    ap.add_argument('--threshold', type=int, default=5,
                    help='Distance de Hamming max (perceptuel ; 0 = identique). Défaut 5.')
    ap.add_argument('--workers', type=int, default=8, help='Threads (I/O, défaut 8)')
    ap.add_argument('--cache',
                    help="Perceptuel : fichier JSON d'empreintes mémorisées (incrémental)")
    ap.add_argument('--auto-move-exact', metavar='DOSSIER',
                    help='Perceptuel : déplacer dans DOSSIER les copies byte-identiques des '
                         'groupes en attente (une copie gardée)')
    ap.add_argument('--dry-run', action='store_true',
                    help='Avec --auto-move-exact : ne rien déplacer, seulement compter')
    ap.add_argument('--merge', action='store_true',
                    help='Perceptuel : conserver les décisions de revue du JSON de sortie existant')
    args = ap.parse_args()

    for r in args.roots:
        if not os.path.isdir(r):
            sys.exit(f"Dossier introuvable : {r}")
    roots, base = _roots_and_base(args.roots, args.base)
    if (args.cache or args.merge or args.auto_move_exact) and args.method != 'perceptual':
        sys.exit("--cache / --merge / --auto-move-exact ne s'appliquent qu'à --method perceptual")

    cache = None
    if args.cache:
        prev_cache = _load_json(args.cache) or {}
        same_algo = prev_cache.get('method') == args.phash
        same_base = prev_cache.get('root') == base
        cache = dict(prev_cache.get('files', {})) if same_algo and same_base else {}
    elif args.merge:
        cache = {}   # sert aussi à identifier les images (SHA-256) pour la fusion
    try:
        report = build_report(roots, method=args.method, hash_method=args.phash,
                              threshold=args.threshold, workers=args.workers, cache=cache,
                              base=base)
    except (RuntimeError, ValueError) as e:
        sys.exit(f"Erreur : {e}")
    out = args.output or os.path.join(base, 'duplicates.json')
    if args.cache:
        write_json_atomic(args.cache, {'method': args.phash, 'root': base,
                                       'files': cache}, indent=None)
    if args.merge:
        # relu JUSTE avant d'écrire : capte les décisions prises pendant le calcul
        try:
            report = merge_decisions(report, _load_json(out), cache=cache)
        except ValueError as e:
            sys.exit(f"Erreur : {e}")
    if args.auto_move_exact:
        auto_move_exact(report, args.auto_move_exact, dry_run=args.dry_run)
    if args.dry_run:
        print("--dry-run : rapport non écrit")
        return
    write_json_atomic(out, report)
    print(f"[{report['method']}] {report['group_count']} groupe(s), "
          f"{report['redundant_files']} fichier(s) redondant(s) → {out}")


if __name__ == '__main__':
    main()
