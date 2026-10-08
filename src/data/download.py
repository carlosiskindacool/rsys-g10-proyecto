import hashlib
import urllib.request

from .config import ROOT, load_config


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_raw(cfg=None):
    """Descarga los archivos de Zenodo. `raw` es inmutable: nunca se sobrescribe."""
    cfg = cfg or load_config()
    raw = ROOT / cfg["paths"]["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in cfg["md5"].items():
        dest = raw / name
        if dest.exists():
            if expected is None:
                print(f"ok (sin md5 de referencia; el actual es {md5sum(dest)}) {name}")
            elif md5sum(dest) == expected:
                print(f"ok (md5 verificado) {name}")
            else:
                raise RuntimeError(f"{dest} existe pero su md5 no coincide; raw es inmutable, no lo sobrescribo.")
            continue
        url = cfg["zenodo_url"].format(name=name)
        print(f"descargando {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"Sin red/fallo al descargar {name}: {e}\nColoca el archivo manualmente en {raw}")
        got = md5sum(tmp)
        if expected is not None and got != expected:
            tmp.unlink()
            raise RuntimeError(f"md5 incorrecto para {name}: {got} != {expected}")
        tmp.rename(dest)
        print(f"ok {name} (md5 {got})")
