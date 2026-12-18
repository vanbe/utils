#!/usr/bin/env python3
"""Interface web de revue des near-duplicates (perceptuels).

Lit le JSON de candidats produit par `image_dedup.py --method perceptual`
(groupes `decision: 'pending'`), affiche une **grille dense** de groupes — les
images d'un groupe côte à côte en vignettes — et permet de **cliquer celles à
GARDER** (la plus grosse est pré-sélectionnée). Après un lot (~50), un POST
**déplace les images écartées vers DOUBLONS_DIR** (jamais supprimées) et marque
les groupes revus dans le JSON. Conçu pour un écran large (4K) : beaucoup de
groupes visibles d'un coup.

Chaque image porte un badge « % de similarité » vs l'image de référence du groupe
(même hash perceptuel que la détection : 100 % = empreinte identique).

Tourne dans le conteneur utils (Flask + Pillow + imagehash) :
    docker run --rm -p 8081:8081 -v <utils>:/opt/utils:ro -v <photos>:/data utils:latest \
        python /opt/utils/actions/picture_utils/review_server.py \
        --candidates /data/.perceptual_candidates.json --doublons /data/Doublons

Chemins aussi lisibles depuis l'environnement : REVIEW_CANDIDATES, REVIEW_DOUBLONS.
"""
import argparse
import io
import json
import os
import threading
import urllib.parse

import imagehash
from flask import Flask, request, send_file, redirect, abort, jsonify

from image_dedup import file_sha256, move_to_dir, perceptual_hash
from PIL import Image, ImageOps

app = Flask(__name__)
_LOCK = threading.Lock()
_THUMB_CACHE = {}          # relpath -> JPEG bytes
_HASH_CACHE = {}           # relpath -> imagehash (même algo que la détection)
_HASHFN = {'ahash': imagehash.average_hash, 'phash': imagehash.phash,
           'dhash': imagehash.dhash, 'whash': imagehash.whash}
CFG = {}                   # rempli dans main()
# Une page déclenche d'un coup ~50 /sim + ~120 /thumb (HTTP/2 via le reverse
# proxy : pas de plafond côté navigateur) et Flask ouvre un thread par requête.
# Une photo < DRAFT_ABOVE_PIXELS est décodée en pleine résolution pour l'empreinte
# (~70 Mo pour 16 Mpx) : sans borne, >100 décodages simultanés = plusieurs Go.
_DECODE = threading.BoundedSemaphore(int(os.environ.get('REVIEW_DECODE_SLOTS', '2')))
_RO = {'key': None, 'data': None}   # cache lecture seule du JSON (clé : mtime, taille)


def _load():
    with open(CFG['candidates'], encoding='utf-8') as f:
        data = json.load(f)
    # la racine peut changer quand le rapport est régénéré (image_dedup --merge)
    CFG['root'] = data.get('root', CFG.get('root', ''))
    return data


def _load_ro():
    """Comme _load(), mais réutilise le dernier parsing tant que le fichier n'a pas
    changé. Le résultat est PARTAGÉ : ne jamais le modifier (lecture seule)."""
    st = os.stat(CFG['candidates'])
    key = (st.st_mtime_ns, st.st_size)
    with _LOCK:
        if _RO['key'] == key:
            return _RO['data']
    data = _load()
    with _LOCK:
        _RO.update(key=key, data=data)
    return data


def _save(data):
    tmp = CFG['candidates'] + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CFG['candidates'])


def _abspath(rel):
    return os.path.join(CFG['root'], rel)


def _pending(data):
    return [g for g in data.get('groups', []) if g.get('decision') == 'pending']


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Revue doublons</title>
<style>
  :root{{--th:150px}}
  body{{margin:0;background:#1e1e1e;color:#ddd;font:13px system-ui}}
  header{{position:sticky;top:0;background:#111;padding:10px 16px;display:flex;
    flex-wrap:wrap;gap:12px;align-items:center;z-index:10;box-shadow:0 2px 8px #0008}}
  header b{{font-size:15px}} .muted{{color:#888}}
  button{{background:#2d6;border:0;color:#003;font-weight:700;padding:9px 18px;
    border-radius:6px;cursor:pointer;font-size:14px}}
  .sizectl{{display:flex;gap:4px;align-items:center;color:#888}}
  .sizectl button{{padding:4px 10px;font-size:12px;background:#333;color:#ccc}}
  .sizectl button.on{{background:#2d6;color:#003}}
  .freed{{color:#888}} .freed b{{color:#2d6;font-size:14px}}
  .pager{{display:flex;gap:8px;align-items:center;color:#888}}
  .pg{{background:#333;color:#ccc;text-decoration:none;padding:6px 12px;
    border-radius:6px;font-weight:700}}
  .pg:hover{{background:#444}}
  .pg.disabled{{opacity:.3;pointer-events:none}}
  #grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));
    gap:10px;padding:12px}}
  .group{{background:#262626;border:1px solid #333;border-radius:6px;padding:6px;
    display:flex;flex-wrap:wrap;gap:4px;align-content:flex-start}}
  .gtools{{flex-basis:100%;display:flex;gap:6px;margin-bottom:2px}}
  .gb{{background:#333;color:#ccc;border:1px solid #555;border-radius:4px;
    padding:3px 9px;font-size:12px;font-weight:600;cursor:pointer}}
  .gb-keep:hover{{background:#2d6;color:#003}}
  .gb-ign:hover{{background:#c33;color:#fff;border-color:#c33}}
  .group.ignored{{opacity:.45;outline:2px dashed #c33;outline-offset:-2px}}
  .group.ignored .gb-ign{{background:#c33;color:#fff;border-color:#c33}}
  .im{{position:relative;cursor:pointer;border:3px solid transparent;border-radius:4px}}
  .im img{{display:block;height:var(--th);width:auto;border-radius:2px}}
  .im.keep{{border-color:#2d6}}
  .im .x{{position:absolute;inset:0;background:#c33a;display:none;
    align-items:center;justify-content:center;font-size:26px;border-radius:2px}}
  .im:not(.keep) .x{{display:flex}}
  .group.ignored .im .x{{display:none}}
  .im .sz{{position:absolute;bottom:0;left:0;background:#000a;padding:1px 4px;font-size:10px}}
  .im .sim{{position:absolute;top:0;right:0;background:#000c;padding:1px 5px;font-size:11px;
    font-weight:700;border-radius:0 2px 0 4px}}
  .sim.s100{{color:#2d6}} .sim.s95{{color:#9e6}} .sim.s90{{color:#ec4}} .sim.slow{{color:#f84}}
</style></head><body>
<header>
  <b>Revue near-duplicates</b>
  <span class="muted">{total} groupes en attente</span>
  <span class="pager">
    <a class="pg {prevdis}" href="/?page={prev}">‹ Préc.</a>
    <span>page {page1}/{pages} <span class="muted">({n} ici)</span></span>
    <a class="pg {nextdis}" href="/?page={next}">Suiv. ›</a>
  </span>
  <span class="sizectl">Vignettes
    <button type="button" data-th="110" onclick="setTh(110,this)">S</button>
    <button type="button" data-th="150" onclick="setTh(150,this)">M</button>
    <button type="button" data-th="210" onclick="setTh(210,this)">L</button>
  </span>
  <span class="freed" title="Taille cumulée des images qui iront dans Doublons/ avec la sélection actuelle">Libéré : <b id="freed">0 Mo</b></span>
  <span style="flex:1"></span>
  <button onclick="submitBatch()">Traiter ce lot ({n}) →</button>
</header>
<div id="grid">{cards}</div>
<script>
const PAGE={page};
function updFreed(){{ let b=0;
  document.querySelectorAll('.group:not(.ignored) .im:not(.keep)').forEach(i=>b+=+i.dataset.size||0);
  const mo=b/1048576; document.getElementById('freed').textContent=
    (mo>=1024?(mo/1024).toFixed(2)+' Go':mo.toFixed(mo<100?1:0)+' Mo'); }}
function toggle(el){{ if(el.closest('.group').classList.contains('ignored')) return;
  el.classList.toggle('keep'); updFreed(); }}
function keepAll(btn){{ const g=btn.closest('.group'); g.classList.remove('ignored');
  g.querySelectorAll('.im').forEach(i=>i.classList.add('keep')); updFreed(); }}
function toggleIgnore(btn){{ btn.closest('.group').classList.toggle('ignored'); updFreed(); }}
updFreed();
function setTh(px,btn){{ document.documentElement.style.setProperty('--th',px+'px');
  localStorage.setItem('th',px);
  document.querySelectorAll('.sizectl button').forEach(b=>b.classList.toggle('on',b===btn)); }}
(function(){{ const px=localStorage.getItem('th')||'150';
  document.documentElement.style.setProperty('--th',px+'px');
  document.querySelectorAll('.sizectl button').forEach(b=>b.classList.toggle('on',b.dataset.th===px)); }})();
function simClass(p){{ return p>=100?'s100':p>=95?'s95':p>=90?'s90':'slow'; }}
document.querySelectorAll('.group').forEach(g=>{{
  fetch('/sim?id='+encodeURIComponent(g.dataset.id)).then(r=>r.json()).then(m=>{{
    g.querySelectorAll('.im').forEach(i=>{{
      const v=m[i.dataset.path]; if(v===undefined||v===null) return;
      const b=i.querySelector('.sim');
      if(i.dataset.ref) {{ b.textContent='réf.'; b.className='sim s100'; }}
      else {{ b.textContent=v+' %'; b.className='sim '+simClass(v); }}
    }});
  }}).catch(()=>{{}});
}});
function submitBatch(){{
  const groups=[...document.querySelectorAll('.group')].map(g=>(
    g.classList.contains('ignored')
      ? {{id:g.dataset.id, ignored:true}}
      : {{id:g.dataset.id, keep:[...g.querySelectorAll('.im.keep')].map(i=>i.dataset.path)}}
  ));
  const bad=groups.filter(g=>!g.ignored && g.keep.length===0);
  if(bad.length && !confirm(bad.length+" groupe(s) sans aucune image gardée → "
     +"TOUTES leurs images iront dans Doublons/. Continuer ?")) return;
  fetch('/process',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{groups}})}}).then(r=>r.json()).then(r=>{{
      location.href='/?page='+PAGE;
    }});
}}
</script></body></html>"""


def _card(group):
    ims = []
    sizes = _sizes(group['paths'])
    keep_default = max(group['paths'], key=lambda r: sizes.get(r, 0))  # la plus grosse
    for rel in group['paths']:
        q = urllib.parse.quote(rel)
        kb = sizes.get(rel, 0) // 1024
        cls = 'im keep' if rel == keep_default else 'im'
        ref = ' data-ref="1"' if rel == keep_default else ''
        ims.append(
            f'<div class="{cls}" data-path="{rel}" data-size="{sizes.get(rel, 0)}"{ref} onclick="toggle(this)">'
            f'<img loading="lazy" src="/thumb?p={q}"><div class="x">✕</div>'
            f'<div class="sim"></div><div class="sz">{kb} Ko</div></div>')
    tools = ('<div class="gtools">'
             '<button type="button" class="gb gb-keep" onclick="keepAll(this)">✓ tout garder</button>'
             '<button type="button" class="gb gb-ign" onclick="toggleIgnore(this)">⊘ ignorer</button>'
             '</div>')
    return f'<div class="group" data-id="{group["id"]}">{tools}{"".join(ims)}</div>'


@app.route('/')
def index():
    data = _load()
    pend = _pending(data)
    total = len(pend)
    if not total:
        return ("<body style='background:#1e1e1e;color:#2d6;font:20px system-ui;"
                "padding:40px'>✅ Plus aucun groupe en attente. Revue terminée.</body>")
    bs = CFG['batch']
    pages = (total + bs - 1) // bs
    try:
        page = int(request.args.get('page', 0))
    except (TypeError, ValueError):
        page = 0
    page = max(0, min(page, pages - 1))
    batch = pend[page * bs:(page + 1) * bs]
    cards = ''.join(_card(g) for g in batch)
    return PAGE.format(
        n=len(batch), total=total, cards=cards,
        page=page, page1=page + 1, pages=pages,
        prev=page - 1, next=page + 1,
        prevdis='disabled' if page == 0 else '',
        nextdis='disabled' if page >= pages - 1 else '')


@app.route('/thumb')
def thumb():
    rel = request.args.get('p', '')
    with _LOCK:
        if rel in _THUMB_CACHE:
            return send_file(io.BytesIO(_THUMB_CACHE[rel]), mimetype='image/jpeg')
    if not os.path.isfile(_abspath(rel)):
        abort(404)
    data, _h = _render(rel)
    if data is None:
        abort(415)
    return send_file(io.BytesIO(data), mimetype='image/jpeg')


def _render(rel, method='dhash'):
    """Ouvre l'image UNE fois : empreinte perceptuelle (sur l'image brute, comme
    image_dedup) + vignette. Les deux sont mises en cache. Nombre de décodages
    simultanés borné par _DECODE (mémoire)."""
    def cached():
        with _LOCK:
            return _THUMB_CACHE.get(rel), _HASH_CACHE.get(rel)

    data, h = cached()
    if data is not None and h is not None:
        return data, h
    with _DECODE:
        data, h = cached()   # rendu entre-temps par une autre requête (/thumb ↔ /sim)
        if data is not None and h is not None:
            return data, h
        try:
            with Image.open(_abspath(rel)) as im:
                h = perceptual_hash(im, _HASHFN.get(method, imagehash.dhash))
            with Image.open(_abspath(rel)) as im:   # ré-ouvert : le draft a pu réduire l'image
                im.draft('RGB', (560, 560))
                im = ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((280, 280))
                buf = io.BytesIO()
                im.save(buf, 'JPEG', quality=80)
                data = buf.getvalue()
        except Exception:
            return None, None
        with _LOCK:
            if len(_THUMB_CACHE) < 4000:
                _THUMB_CACHE[rel] = data
            if len(_HASH_CACHE) < 50000:
                _HASH_CACHE[rel] = h
    return data, h


def _sizes(paths):
    out = {}
    for rel in paths:
        try:
            out[rel] = os.path.getsize(_abspath(rel))
        except OSError:
            out[rel] = 0
    return out


@app.route('/sim')
def sim():
    """% de similarité de chaque image du groupe vs la référence (la plus grosse,
    pré-sélectionnée) = 1 − distance de Hamming / nb de bits de l'empreinte."""
    gid = request.args.get('id', '')
    g = next((x for x in _load_ro().get('groups', []) if x.get('id') == gid), None)
    if not g:
        abort(404)
    method = g.get('method', 'dhash')
    sizes = _sizes(g['paths'])
    ref = max(g['paths'], key=lambda r: sizes.get(r, 0))
    # séquentiel : le parallélisme vient déjà des requêtes concurrentes, borné par _DECODE
    hashes = {r: _render(r, method)[1] for r in g['paths']}
    href = hashes.get(ref)
    out = {}
    for rel, h in hashes.items():
        if h is None or href is None:
            out[rel] = None
        else:
            bits = h.hash.size
            out[rel] = round(100 * (1 - (h - href) / bits), 1)
    return jsonify(out)


def _remember_content(g, rels):
    """Mémorise le SHA-256 des images jugées : la fusion des relances (image_dedup
    --merge) les reconnaît ensuite même après déplacement (classement)."""
    known = g.setdefault('sha256', {})
    for rel in rels:
        if rel not in known:
            try:
                known[rel] = file_sha256(_abspath(rel))
            except OSError:
                pass


@app.route('/process', methods=['POST'])
def process():
    payload = request.get_json(force=True)
    moved, kept_all, skipped, errors = 0, 0, 0, 0
    os.makedirs(CFG['doublons'], exist_ok=True)
    with _LOCK:
        data = _load()
        by_id = {g['id']: g for g in data.get('groups', [])}
        for pg in payload.get('groups', []):
            g = by_id.get(pg.get('id'))
            if not g or g.get('decision') != 'pending':
                continue
            if pg.get('ignored'):
                g['decision'] = 'skipped'   # parqué hors file, rien déplacé
                _remember_content(g, g['paths'])
                skipped += 1
                continue
            keep = set(pg.get('keep', []))
            discard = [r for r in g['paths'] if r not in keep]
            _remember_content(g, g['paths'])   # avant tout déplacement
            if not discard:
                g['decision'] = 'kept_all'   # tout gardé = pas un doublon
                kept_all += 1
                continue
            done = []
            for rel in discard:
                src = _abspath(rel)
                try:
                    move_to_dir(src, CFG['doublons'])
                    done.append(rel)
                    moved += 1
                except Exception as e:
                    print(f"[review] échec move {src}: {e}")
                    errors += 1
            g['decision'] = 'reviewed'
            g['kept'] = sorted(keep)
            g['moved_to_doublons'] = done
        _save(data)
    print(f"[review] lot traité : {moved} déplacés, {kept_all} gardés-entiers, "
          f"{skipped} ignorés, {errors} erreurs")
    return {'moved': moved, 'kept_all': kept_all, 'skipped': skipped, 'errors': errors}


def main():
    ap = argparse.ArgumentParser(description="UI web de revue des near-duplicates.")
    ap.add_argument('--candidates', default=os.environ.get('REVIEW_CANDIDATES'),
                    help='JSON des groupes (image_dedup --method perceptual)')
    ap.add_argument('--doublons', default=os.environ.get('REVIEW_DOUBLONS'),
                    help='Dossier où déplacer les images écartées')
    ap.add_argument('--batch', type=int, default=50, help='Groupes par lot')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8081)
    args = ap.parse_args()
    if not args.candidates or not args.doublons:
        ap.error('--candidates et --doublons requis (ou REVIEW_CANDIDATES / REVIEW_DOUBLONS)')

    if not os.path.isfile(args.candidates):
        raise SystemExit(f"Candidats introuvables : {args.candidates}")
    data = json.load(open(args.candidates, encoding='utf-8'))
    CFG.update(candidates=args.candidates, doublons=args.doublons,
               batch=args.batch, root=data.get('root', ''))
    print(f"Revue : {len(_pending(data))} groupes en attente | root={CFG['root']} "
          f"| http://0.0.0.0:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == '__main__':
    main()
