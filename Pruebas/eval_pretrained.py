#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_pretrained_es.py

Corre el modelo ESPAÑOL PREENTRENADO de Ma et al. (CMU-MOSEAS, solo video; 44.5 % de WER en su
benchmark) sobre TUS clips de validación (o test), sin entrenar nada, y compara con tu modelo.

Para qué sirve: decide si el problema es tu modelo / tu cantidad de datos, o si está en los datos.
  - Si el preentrenado da un WER razonable en tus clips, tu pipeline y tus etiquetas están bien.
  - Si también da ~100 %, hay que revisar la sincronía video-texto, las etiquetas y el recorte.

Qué necesita (todo lo descargás vos; este script no baja nada):
  1) El repo de Ma et al. clonado:
       git clone https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages
  2) Los pesos del modelo español y (opcional) su modelo de lenguaje, desde el model zoo del README
     de ese repo, descomprimidos en estas carpetas DENTRO del repo clonado:
       benchmarks/CMUMOSEAS/models/es/CMUMOSEAS_V_ES_WER44.5/{model.pth, model.json}
       benchmarks/CMUMOSEAS/language_models/es/lm_es/{model.pth, model.json}      (para usar LM)
  3) Python 3.10 o 3.11 (el repo de Ma et al. usa distutils, que Python 3.12 ya no trae),
     con torch, numpy, pandas, opencv-python y las dependencias de ese repo.

Uso (desde la raíz de lipreader-ar):
  python eval_pretrained_es.py --vsr-repo C:\\ruta\\Visual_Speech_Recognition_for_Multiple_Languages --n 200
  python eval_pretrained_es.py --vsr-repo ... --n 200 --no-lm          # sin modelo de lenguaje
  python eval_pretrained_es.py --vsr-repo ... --n 0                    # toda la validación (lento)

Los clips se preparan igual que en su pipeline: 25 fps, recorte de boca de 96x96 en escala de grises,
recorte central de 88x88 y normalización (0.421, 0.165). Val/test salen del split congelado
(data/split_videos.json) o, si no existe, de val/test_predictions.csv.

Licencia: el LICENSE de ese repo limita el uso a investigación individual y estudio privado (y a
prototipos de comparación); los encabezados de los .py dicen Apache 2.0 y los pesos no declaran
licencia. Leelo antes de usar el modelo más allá de un trabajo académico.
"""
import argparse
import json
import sys
import time
import unicodedata
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

BIN_LARGOS = [(1, 2), (3, 4), (5, 8), (9, 14), (15, 999)]


# ----------------------------------------------------------------------------- texto y métricas
def sin_tildes(s):
    """Quita tildes y diéresis (deja la ñ). Sirve si el modelo preentrenado no emite tildes."""
    out = []
    for ch in unicodedata.normalize("NFD", s):
        if unicodedata.category(ch) == "Mn" and ch != "\u0303":
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _lev_py(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


try:
    from rapidfuzz.distance import Levenshtein as _L

    def edit_distance(a, b):
        return _L.distance(a, b)
except Exception:  # sin rapidfuzz: versión en Python puro (más lenta, mismo resultado)
    edit_distance = _lev_py


def errores(ref, hyp):
    """(errores de palabra, palabras de ref, errores de carácter, caracteres de ref)."""
    rw, hw = ref.split(), hyp.split()
    return edit_distance(rw, hw), len(rw), edit_distance(ref, hyp), len(ref)


def resumen(df, ref_col, hyp_col):
    we = wn = ce = cn = 0
    for r, h in zip(df[ref_col], df[hyp_col]):
        a, b, c, d = errores(r, h)
        we, wn, ce, cn = we + a, wn + b, ce + c, cn + d
    return we / max(wn, 1), ce / max(cn, 1)


# ----------------------------------------------------------------------------- datos
def cargar_clips(args, normalize_text):
    data = Path(args.data_dir)
    m = pd.read_parquet(data / "clips_metadata.parquet")
    m["label"] = m["label"].astype(str).apply(normalize_text)
    m = m[m["label"].str.len() > 0].copy()
    m["video_id"] = m["path"].apply(lambda p: Path(str(p).replace("\\", "/")).parent.name)
    m["clip"] = m["path"].apply(lambda p: Path(str(p).replace("\\", "/")).name)

    split_json = data / "split_videos.json"
    if split_json.exists():
        ids = set(json.load(open(split_json, encoding="utf-8"))[args.split])
        origen = split_json.name
    else:
        csv = data / f"{args.split}_predictions.csv"
        ids = set(pd.read_csv(csv)["video_id"].astype(str))
        origen = csv.name
    m = m[m["video_id"].astype(str).isin(ids)].reset_index(drop=True)
    print(f"Split '{args.split}' desde {origen}: {m.video_id.nunique()} videos, {len(m)} clips")

    if args.n and args.n < len(m):
        m = m.sample(args.n, random_state=args.seed).sort_values(["video_id", "clip"]).reset_index(drop=True)
        print(f"Subconjunto aleatorio (semilla {args.seed}): {len(m)} clips")
    return m


def leer_clip_gris(path):
    """Clip -> uint8 (T, 96, 96) en escala de grises, como el VideoProcess de Ma et al."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("no se pudo abrir el clip")
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if g.shape != (96, 96):
            g = cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA)
        frames.append(g)
    cap.release()
    if len(frames) < 5:
        raise RuntimeError(f"clip demasiado corto ({len(frames)} frames)")
    return np.stack(frames)


def a_tensor(video_gris):
    """Misma transformación que pipelines/data/transforms.py -> VideoTransform(speed_rate=1):
    (T,96,96) -> (1,T,96,96) -> /255 -> CenterCrop(88) -> Normalize(0.421, 0.165)."""
    x = torch.from_numpy(video_gris).float().unsqueeze(0) / 255.0
    x = x[..., 4:92, 4:92]
    return (x - 0.421) / 0.165


# ----------------------------------------------------------------------------- modelo
def construir_modelo(args, device):
    vsr = Path(args.vsr_repo).resolve()
    if not (vsr / "pipelines" / "model.py").exists():
        sys.exit(f"No encuentro pipelines/model.py en {vsr}. --vsr-repo tiene que ser el repo clonado de Ma et al.")
    sys.path.insert(0, str(vsr))

    cfg_path = Path(args.config) if args.config else vsr / "configs" / "CMUMOSEAS_V_ES_WER44.5.ini"
    cfg = ConfigParser()
    cfg.read(cfg_path)

    def ruta(clave):
        return str(vsr / cfg.get("model", clave))

    model_path, model_conf = ruta("model_path"), ruta("model_conf")
    faltan = [p for p in (model_path, model_conf) if not Path(p).exists()]
    if faltan:
        sys.exit("Faltan archivos del modelo español (descargalos del model zoo del README de Ma et al.):\n  "
                 + "\n  ".join(faltan))

    rnnlm = rnnlm_conf = None
    if not args.no_lm:
        rnnlm, rnnlm_conf = ruta("rnnlm"), ruta("rnnlm_conf")
        faltan = [p for p in (rnnlm, rnnlm_conf) if not Path(p).exists()]
        if faltan:
            sys.exit("Falta el modelo de lenguaje en español:\n  " + "\n  ".join(faltan)
                     + "\nDescargalo o corré con --no-lm.")

    beam = args.beam or cfg.getint("decode", "beam_size")
    ctc_w = cfg.getfloat("decode", "ctc_weight") if args.ctc_weight is None else args.ctc_weight
    lm_w = cfg.getfloat("decode", "lm_weight") if args.lm_weight is None else args.lm_weight
    penalty = cfg.getfloat("decode", "penalty")
    print(f"Modelo: {model_path}\nLM: {rnnlm or 'no'} | beam {beam} | ctc_weight {ctc_w} | "
          f"lm_weight {lm_w if rnnlm else 0} | fps de entrada esperado por el modelo: {cfg.get('model', 'v_fps')}")

    from pipelines.model import AVSR  # del repo de Ma et al.
    return AVSR("video", model_path, model_conf, rnnlm=rnnlm, rnnlm_conf=rnnlm_conf, penalty=penalty,
                ctc_weight=ctc_w, lm_weight=(lm_w if rnnlm else 0.0), beam_size=beam, device=device)


# ----------------------------------------------------------------------------- reporte
def linea(nombre, wer, cer):
    return f"  {nombre:<46s} WER {wer * 100:6.1f} %   CER {cer * 100:6.1f} %"


def reportar(df, args, normalize_text):
    print("\n" + "=" * 78)
    print(f"RESULTADOS: {len(df)} clips de '{args.split}'")
    print("=" * 78)
    w, c = resumen(df, "ref", "hyp")
    print(linea("Preentrenado (texto normalizado igual que el tuyo)", w, c))
    df = df.assign(ref_st=df["ref"].apply(sin_tildes), hyp_st=df["hyp"].apply(sin_tildes))
    w2, c2 = resumen(df, "ref_st", "hyp_st")
    print(linea("Preentrenado (sin tildes en ref e hipótesis)", w2, c2))

    csv = Path(args.data_dir) / f"{args.split}_predictions.csv"
    if csv.exists():
        b = pd.read_csv(csv).fillna("")
        b["clip"] = b["clip"].astype(str)
        j = df.merge(b, on=["video_id", "clip"], how="inner", suffixes=("", "_mio"))
        if len(j):
            print(linea(f"Tu modelo, mismos {len(j)} clips ({csv.name})",
                        j.word_errors.sum() / j.n_words.sum(), j.char_errors.sum() / j.n_chars.sum()))

    exactas = int((df["ref"] == df["hyp"]).sum())
    print(f"\n  Frases exactamente iguales a la referencia: {exactas} de {len(df)}")
    print("\n  Por largo de la frase (WER del preentrenado):")
    nw = df["ref"].str.split().str.len()
    for a, b in BIN_LARGOS:
        s = df[(nw >= a) & (nw <= b)]
        if len(s):
            sw, sc = resumen(s, "ref", "hyp")
            print(f"    {a:>2}-{b if b < 999 else '+':<3} palabras: {len(s):4d} clips | WER {sw * 100:6.1f} % | CER {sc * 100:6.1f} %")
    print("\n  Ejemplos:")
    for _, r in df.head(args.preview).iterrows():
        print(f"    REAL: {r['ref']!r}\n    PRED: {r['hyp']!r}\n")
    print(f"  Detalle por clip en: {args.out}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Evalúa el modelo español preentrenado de Ma et al. sobre tus clips.")
    ap.add_argument("--vsr-repo", required=True, help="carpeta del repo clonado de Ma et al.")
    ap.add_argument("--repo", default=".", help="raíz de lipreader-ar (para importar corrector.texto)")
    ap.add_argument("--data-dir", default="Modelo/notebooks/data", help="carpeta con clips_metadata.parquet y el split")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--n", type=int, default=200, help="clips a evaluar (0 = todos)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=None, help=".ini de Ma et al. (por defecto, el español)")
    ap.add_argument("--no-lm", action="store_true", help="decodificar sin modelo de lenguaje")
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--lm-weight", type=float, default=None)
    ap.add_argument("--ctc-weight", type=float, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="CSV de salida (por defecto resultados_preentrenado_es_<split>.csv)")
    ap.add_argument("--no-resume", action="store_true", help="empezar de cero aunque exista el CSV de salida")
    ap.add_argument("--preview", type=int, default=5)
    args = ap.parse_args()
    args.out = args.out or f"resultados_preentrenado_es_{args.split}.csv"

    sys.path.insert(0, str(Path(args.repo).resolve()))
    try:
        from corrector.texto import normalize_text
    except Exception as e:
        sys.exit(f"No pude importar corrector.texto desde {Path(args.repo).resolve()}: {e}\n"
                 "Corré el script desde la raíz de lipreader-ar o pasá --repo.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    clips = cargar_clips(args, normalize_text)
    model = construir_modelo(args, device)

    # reanudable: si el CSV ya existe se saltean los clips hechos
    hechos, filas = set(), []
    out = Path(args.out)
    if out.exists() and not args.no_resume:
        prev = pd.read_csv(out).fillna("")
        filas = prev.to_dict("records")
        hechos = set(zip(prev["video_id"].astype(str), prev["clip"].astype(str)))
        print(f"Reanudando: {len(hechos)} clips ya procesados en {out}")
    pendientes = clips[[(str(v), str(c)) not in hechos for v, c in zip(clips["video_id"], clips["clip"])]]

    t0 = time.time()
    fallidos = 0
    for k, (_, r) in enumerate(pendientes.iterrows(), 1):
        try:
            data = a_tensor(leer_clip_gris(r["path"]))
            hyp_raw = model.infer(data)
        except Exception as e:  # un clip roto no frena la corrida
            fallidos += 1
            print(f"  [!] {r['video_id']}/{r['clip']}: {type(e).__name__}: {e}")
            continue
        filas.append({"video_id": r["video_id"], "clip": r["clip"], "ref": r["label"],
                      "hyp_raw": hyp_raw, "hyp": normalize_text(hyp_raw)})
        if k % 10 == 0 or k == len(pendientes):
            pd.DataFrame(filas).to_csv(out, index=False, encoding="utf-8")
            el = time.time() - t0
            print(f"  {k}/{len(pendientes)} clips | {el / k:.1f} s/clip | quedan ~{(len(pendientes) - k) * el / k / 60:.1f} min")
    if filas:
        pd.DataFrame(filas).to_csv(out, index=False, encoding="utf-8")
    if fallidos:
        print(f"Clips que fallaron: {fallidos}")

    if not filas:
        sys.exit("No se procesó ningún clip.")
    df = pd.DataFrame(filas).fillna("")
    df["video_id"], df["clip"] = df["video_id"].astype(str), df["clip"].astype(str)
    reportar(df, args, normalize_text)


if __name__ == "__main__":
    main()