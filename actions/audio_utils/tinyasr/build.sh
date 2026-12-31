#!/usr/bin/env bash
# Installe le moteur de transcription tinyasr (Apache-2.0) : compile la bibliothèque depuis la
# source et télécharge les modèles. Rien n'est versionné ici ; tout va dans vendor/ (gitignoré).
# Version et empreintes ÉPINGLÉES : pour en changer, mettre à jour COMMIT et les sommes ensemble.
#   bash build.sh            installe ce qui manque
#   bash build.sh --force    recompile et retélécharge
set -euo pipefail

COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
REPO=https://github.com/dkaraush/tinyasr
MODELS="
  7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20  en-es-it-pt.tzf.gz
  bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226  fr-de.tzf.gz
  f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234  nl-sv-no-da-is-af.tzf.gz
  4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13  silero_vad.onnx.gz
  3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79  tinylid.bin.gz
"
here="$(cd "$(dirname "$0")" && pwd)"
dest="$here/../../../vendor/tinyasr"
mkdir -p "$dest/models"; dest="$(cd "$dest" && pwd)"
[ "${1:-}" = --force ] && rm -f "$dest/COMMIT" "$dest"/models/*

for bin in git curl gzip sha256sum; do
  command -v "$bin" >/dev/null 2>&1 || { echo "Erreur : '$bin' introuvable." >&2; exit 1; }
done
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

# ── Modèles (~150 Mo) ────────────────────────────────────────────────────────
while read -r sum gz; do
  [ -n "$sum" ] || continue
  name="${gz%.gz}"
  [ -s "$dest/models/$name" ] && [ "$(cat "$dest/models/COMMIT" 2>/dev/null)" = "$COMMIT" ] && continue
  echo "  modèle $name…"
  curl -fsSL --retry 3 -o "$tmp/$gz" "https://raw.githubusercontent.com/dkaraush/tinyasr/$COMMIT/models/$gz"
  echo "$sum  $tmp/$gz" | sha256sum -c --quiet || { echo "Erreur : empreinte inattendue pour $gz." >&2; exit 1; }
  gzip -dc "$tmp/$gz" > "$tmp/$name" && mv "$tmp/$name" "$dest/models/$name" && rm -f "$tmp/$gz"
done <<< "$MODELS"
echo "$COMMIT" > "$dest/models/COMMIT"

# ── Bibliothèque ─────────────────────────────────────────────────────────────
if [ -s "$dest/libtinyasr.so" ] && [ "$(cat "$dest/COMMIT" 2>/dev/null)" = "$COMMIT" ]; then
  echo "OK → tinyasr déjà installé ($dest)"; exit 0
fi
command -v cc >/dev/null 2>&1 || { echo "Erreur : compilateur C absent (sudo apt-get install build-essential)." >&2; exit 1; }

# Sources seules : le dépôt porte 1,3 Go de modèles, qu'on ne télécharge pas.
git init -q "$tmp/src"
git -C "$tmp/src" remote add origin "$REPO"
git -C "$tmp/src" sparse-checkout set --no-cone /src/ /Cargo.toml /README.md
git -C "$tmp/src" fetch -q --depth 1 --filter=blob:none origin "$COMMIT"
git -C "$tmp/src" checkout -q FETCH_HEAD

# Rust ≥ 1.85 (édition 2024). Absent ou trop vieux : toolchain TEMPORAIRE, supprimée à la fin.
ok_rust() { command -v cargo >/dev/null 2>&1 && [ "$(printf '1.85\n%s\n' "$(cargo --version | cut -d' ' -f2)" | sort -V | head -1)" = 1.85 ]; }
[ -x "$HOME/.cargo/bin/cargo" ] && PATH="$HOME/.cargo/bin:$PATH"
if ! ok_rust; then
  echo "  Rust ≥ 1.85 absent — toolchain temporaire (~600 Mo, supprimée après)…"
  export RUSTUP_HOME="$tmp/rustup" CARGO_HOME="$tmp/cargo"
  curl -fsSL https://sh.rustup.rs -o "$tmp/rustup.sh"
  sh "$tmp/rustup.sh" -y -q --profile minimal --default-toolchain 1.94.0 --no-modify-path >/dev/null
  PATH="$tmp/cargo/bin:$PATH"
fi
echo "  compilation de tinyasr (~1 min)…"
(cd "$tmp/src" && cargo rustc -q --release --features c-api --crate-type cdylib --target-dir "$tmp/target" 2>"$tmp/log") \
  || { tail -20 "$tmp/log" >&2; exit 1; }
mv "$tmp/target/release/libtinyasr.so" "$dest/libtinyasr.so"
echo "$COMMIT" > "$dest/COMMIT"
echo "OK → $dest"
