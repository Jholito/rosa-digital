#!/usr/bin/env python3
# ============================================================
#  QUE INSTALAR ANTES DE EJECUTAR (con VS Code)
# ============================================================
#  1. Python: https://www.python.org/downloads/
#     En Windows, marcar "Add Python to PATH" al instalar.
#  2. En VS Code, la extension "Python" (de Microsoft).
#  3. Abrir la terminal de VS Code (menu Terminal > New Terminal)
#     y escribir:
#
#         python -m pip install numpy pillow opencv-python
#
#  4. Ejecutar con el boton de play (arriba a la derecha) o con:
#
#         python rosaejecutable.py
#
#  La ventana tarda unos segundos en abrirse.
# ============================================================
"""Rosa digital: una flor 3D hecha solo de caracteres.

Uso:
    python rosaejecutable.py                          # abre una ventana y la rosa se arma en vivo
    python rosaejecutable.py --texto "Te quiero"      # la rosa se escribe con tu frase
    python rosaejecutable.py --color 255,190,40       # rosa amarilla
    python rosaejecutable.py --video                  # en vez de la ventana, guarda rosa.mp4

En la ventana: R la arma de nuevo, Q o Esc cierra.
Solo --video necesita ffmpeg. Si hay gcc lo usa para ir mas rapido.
"""
import argparse
import ctypes
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ANCHO, ALTO, FPS, SEGUNDOS = 1080, 1920, 30, 15
TOTAL = FPS * SEGUNDOS
CORTE = 1370                      # donde empieza el panel de codigo
PI = np.pi
FUENTES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
]


def fuente(px):
    for ruta in FUENTES:
        if Path(ruta).exists():
            return ImageFont.truetype(ruta, px)
    return ImageFont.load_default(px)


def suave(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------- estampado de caracteres (C si se puede, numpy si no) ----------
CODIGO_C = """
#include <math.h>
void estampar(int n, const int *x, const int *y, const int *g, const float *c,
              const float *atlas, int gw, int gh, int w, int h, float *acc,
              unsigned char *out) {
  for (int i = 0; i < n; i++) {
    const float *a = atlas + g[i] * gw * gh;
    for (int j = 0; j < gh; j++) {
      float *p = acc + 3 * ((y[i] + j) * w + x[i]);
      for (int k = 0; k < gw; k++, a++, p += 3) {
        p[0] += *a * c[3*i]; p[1] += *a * c[3*i+1]; p[2] += *a * c[3*i+2];
      }
    }
  }
  for (int i = 0; i < w * h * 3; i++)
    out[i] = acc[i] > 0 ? (unsigned char)(255.f * (1.f - expf(-1.5f * acc[i]))) : 0;
}"""


def compilar():
    gcc = shutil.which("gcc") or shutil.which("cc")
    if not gcc:
        return None
    try:
        d = Path(tempfile.mkdtemp())
        (d / "e.c").write_text(CODIGO_C)
        subprocess.run([gcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC",
                        str(d / "e.c"), "-o", str(d / "e.so"), "-lm"],
                       check=True, capture_output=True)
        return ctypes.CDLL(str(d / "e.so")).estampar
    except (OSError, subprocess.CalledProcessError):
        return None


def estampar(func, x, y, g, c, atlas):
    acc = np.zeros((CORTE, ANCHO, 3), np.float32)
    gh, gw = atlas.shape[1:]
    if func:
        out = np.empty((CORTE, ANCHO, 3), np.uint8)
        arr = [np.ascontiguousarray(a, t) for a, t in
               [(x, np.int32), (y, np.int32), (g, np.int32), (c, np.float32)]]
        func(len(x), *[a.ctypes.data_as(ctypes.c_void_p) for a in (*arr, atlas)],
             gw, gh, ANCHO, CORTE, acc.ctypes.data_as(ctypes.c_void_p),
             out.ctypes.data_as(ctypes.c_void_p))
        return out
    idx, val, cual = [], [], []
    for letra in np.unique(g):
        dy, dx = np.nonzero(atlas[letra] > 0)
        j = np.nonzero(g == letra)[0]
        idx.append(((y[j, None] + dy) * ANCHO + x[j, None] + dx).ravel())
        val.append(np.tile(atlas[letra][dy, dx], len(j)))
        cual.append(np.repeat(j, len(dy)))
    if idx:
        idx, val, cual = map(np.concatenate, (idx, val, cual))
        for k in range(3):
            acc[..., k] = np.bincount(idx, val * c[cual, k], ANCHO * CORTE).reshape(CORTE, ANCHO)
    return (255 * (1 - np.exp(-1.5 * acc))).astype(np.uint8)


# ---------- geometria: cada pieza es una superficie (u, v) -> xyz ----------
def petalos(u, v, abre):
    """Una espiral continua que se pliega en petalos."""
    borde = 1 - 0.5 * (1.25 * (1 - np.mod(3.6 * v, 2 * PI) / PI) ** 2 - 0.25) ** 2
    giro = PI / 2 * np.exp(-v / (8 * PI)) * (0.16 + 0.84 * abre)
    curva = 1.95653 * u**2 * (1.27689 * u - 1) ** 2 * np.sin(giro)
    r = borde * (u * np.sin(giro) + curva * np.cos(giro))
    y = borde * (u * np.cos(giro) - curva * np.sin(giro))
    return np.stack([r * np.cos(v), y, r * np.sin(v)], -1) * 1.12


def eje(s):
    """Linea central del tallo; s=0 en la flor, s=1 abajo."""
    return np.stack([0.10 * np.sin(s * 2.6), -2.35 * s, 0.05 * np.sin(s * 4)], -1)


def tallo(u, v, abre):
    r = 0.050 + 0.012 * u + 0.05 * np.exp(-u * 45)
    p = eje(u)
    p[..., 0] += r * np.cos(v)
    p[..., 2] += r * np.sin(v)
    return p


def hoja(s0, angulo, largo):
    def f(u, v, abre):
        ancho = 0.27 * largo * np.maximum(np.sin(PI * u**0.8), 0) ** 0.85 * v
        ancho = ancho * (1 + 0.05 * np.sin(u * 60))
        lejos = largo * u
        alto = largo * (0.75 * u - 0.95 * u**2) + 0.35 * np.abs(ancho)
        x = lejos * np.cos(angulo) - ancho * np.sin(angulo)
        z = lejos * np.sin(angulo) + ancho * np.cos(angulo)
        return np.stack([x, alto, z], -1) + eje(np.array(s0))
    return f


def sepalo(angulo):
    def f(u, v, abre):
        ancho = 0.15 * np.sin(PI * (0.15 + 0.85 * u)) * v
        r = 0.05 + (0.20 + 0.42 * abre) * u
        y = -0.04 + (0.55 - 0.62 * abre) * u - 0.16 * u**2 * abre
        return np.stack([r * np.cos(angulo) - ancho * np.sin(angulo), y,
                         r * np.sin(angulo) + ancho * np.cos(angulo)], -1)
    return f


def escribir(f, u0, u1, v0, v1, filas, paso):
    """Pone caracteres en renglones, separados por distancia real."""
    us, vs = [], []
    v = np.linspace(v0, v1, 6000)
    for u in np.linspace(u0, u1, filas):
        p = f(np.full_like(v, u), v, 1.0)
        largo = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        donde = np.arange(0, largo[-1], paso)
        us.append(np.full(len(donde), u))
        vs.append(np.interp(donde, largo, v))
    return np.concatenate(us), np.concatenate(vs)


class Rosa:
    def __init__(self, texto, color):
        azar = np.random.default_rng(14)
        self.color = np.array(color) / 255
        self.piezas = []
        lista = [(petalos, 0.10, 1.0, 0.0, 17 * PI, 62, 0.0250, "flor"),
                 (tallo, 0.0, 1.0, 0.0, 2 * PI, 120, 0.0240, "tallo")]
        for s0, ang, largo in [(0.36, 2.9, 1.0), (0.44, 0.15, 0.95), (0.60, 1.2, 0.85)]:
            lista.append((hoja(s0, ang, largo), 0.0, 1.0, -1, 1, 52, 0.0210, "hoja"))
        for k in range(5):
            lista.append((sepalo(k * 2 * PI / 5), 0, 1, -1, 1, 24, 0.0220, "sepalo"))
        inicio = 0
        for f, a, b, c, d, filas, paso, tipo in lista:
            u, v = escribir(f, a, b, c, d, filas, paso)
            self.piezas.append((f, u, v, tipo, slice(inicio, inicio + len(u))))
            inicio += len(u)
        self.n = inicio
        limpio = "".join(texto.split()) or "rosa"
        limpio = "".join(c for c in limpio if c.isprintable())
        self.letras = sorted(set(limpio))
        pos = {c: i for i, c in enumerate(self.letras)}
        serie = np.array([pos[c] for c in limpio])
        self.glifo = serie[np.arange(self.n) % len(serie)]
        # momento en que aparece cada caracter: tallo, hojas y luego flor
        self.nace = np.empty(self.n)
        for f, u, v, tipo, tramo in self.piezas:
            r = azar.random(len(u))
            self.nace[tramo] = {
                "tallo": 0.2 + 2.0 * (1 - u), "hoja": 1.5 + 1.5 * u,
                "sepalo": 2.2 + 0.7 * u, "flor": 2.4 + 2.6 * u}[tipo] + 0.5 * r
        self.desvio = azar.normal(size=(self.n, 3)) * [0.9, 0.7, 0.9]
        self.brillo = azar.uniform(0.72, 1.12, self.n)
        self.fase = azar.random(self.n) * 2 * PI
        # algunos caracteres del borde se sueltan
        flor = self.piezas[0]
        self.suelto = np.zeros(self.n, bool)
        self.suelto[flor[4]] = (flor[1] > 0.8) & (azar.random(len(flor[1])) < 0.05)
        self.parte = azar.uniform(7.2, 14.5, self.n)
        self.preparar_glifos()

    def preparar_glifos(self):
        """Dibuja cada letra una sola vez en un atlas."""
        fnt = fuente(13)
        self.atlas = np.zeros((len(self.letras), 17, 12), np.float32)
        for i, c in enumerate(self.letras):
            im = Image.new("L", (12, 17))
            ImageDraw.Draw(im).text((2, 1), c, font=fnt, fill=255)
            self.atlas[i] = np.asarray(im, np.float32) / 255
        self.func = compilar()

    def puntos(self, t):
        abre = suave(t, 4.6, 8.6) + 0.015 * np.sin(t * 1.3)
        P, N, C = (np.empty((self.n, 3)) for _ in range(3))
        e = 1e-3
        verde = np.array([0.10, 0.80, 0.42])
        for f, u, v, tipo, s in self.piezas:
            p = f(u, v, abre)
            nrm = np.cross(f(u + e, v, abre) - p, f(u, v + e, abre) - p)
            P[s] = p
            N[s] = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
            if tipo == "flor":
                luz = (0.16 + 0.84 * u**2.4)[:, None]
                C[s] = self.color * luz * 1.25 + 0.10 * (u**9)[:, None]
            elif tipo == "hoja":
                vena = np.exp(-(v / 0.07) ** 2) + 0.45 * (np.sin(u * 42 - np.abs(v) * 9) > 0.9)
                C[s] = verde * (0.55 + 0.6 * vena)[:, None]
            else:
                C[s] = verde * 0.62
        return P, N, C

    def dibujar(self, t):
        P, N, C = self.puntos(t)
        llega = suave(t, self.nace, self.nace + 0.9)
        P = P + self.desvio * ((1 - llega) ** 2)[:, None]
        cae = np.where(self.suelto, np.maximum(t - self.parte, 0) % 7.5, 0)
        P[:, 0] += cae * 0.22 * np.cos(self.fase) + 0.05 * np.sin(cae * 3 + self.fase) * (cae > 0)
        P[:, 2] += cae * 0.22 * np.sin(self.fase)
        P[:, 1] += 0.10 * cae - 0.075 * cae**2
        # camara
        giro = -0.55 + t * 0.105
        alza = 0.42 + 0.12 * suave(t, 5, 10)
        cg, sg, ca, sa = np.cos(giro), np.sin(giro), np.cos(alza), np.sin(alza)
        R = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array(
            [[cg, 0, sg], [0, 1, 0], [-sg, 0, cg]])
        q = (P + [0, 0.62, 0]) @ R.T
        n = N @ R.T
        prof = 6.2 - q[:, 2]
        escala = 2180 / prof
        sx = ANCHO / 2 + q[:, 0] * escala
        sy = 775 - q[:, 1] * escala
        ok = (llega > 0.01) & (sx > 8) & (sx < ANCHO - 8) & (sy > 10) & (sy < CORTE - 11)
        # oclusion: lo que queda detras de un petalo no se dibuja
        k = 9
        zb = np.full((CORTE // k + 2, ANCHO // k + 2), 99.0)
        ix, iy = (sx / k).astype(int), (sy / k).astype(int)
        solido = ok & (llega > 0.95) & (cae == 0)
        np.minimum.at(zb, (iy[solido], ix[solido]), prof[solido])
        zb = cv2.erode(zb, np.ones((2, 2)))
        dif = np.zeros(self.n)
        dif[ok] = prof[ok] - zb[iy[ok], ix[ok]]
        visible = np.clip(1 - (dif - 0.05) / 0.09, 0.0, 1)
        # luz
        sol = np.array([-0.45, 0.72, 0.53])
        luz = 0.30 + 0.85 * np.abs(n @ sol) ** 1.3
        niebla = np.clip(1.25 - (prof - 5.3) * 0.28, 0.35, 1.2)
        fuerza = luz * visible * niebla * self.brillo * (0.25 + 0.75 * llega)
        fuerza *= np.clip(1 - cae / 4.5, 0, 1)
        fuerza *= 1 + 0.10 * np.sin(t * 5 + self.fase)
        chispa = (1 - llega) * 0.5 + (cae > 0) * 0.35
        C = C * fuerza[:, None] + self.color * (chispa * ok)[:, None] * 0.5
        ok &= C.max(1) > 0.02
        # estampar caracteres
        x = np.rint(sx[ok]).astype(int) - 6
        y = np.rint(sy[ok]).astype(int) - 8
        img = estampar(self.func, x, y, self.glifo[ok], C[ok], self.atlas)
        return self.resplandor(img), int((llega > 0.5).sum())

    @staticmethod
    def resplandor(img):
        chica = cv2.resize(img, (ANCHO // 4, CORTE // 4), interpolation=cv2.INTER_AREA)
        halo = cv2.addWeighted(cv2.GaussianBlur(chica, (0, 0), 3), 0.45,
                               cv2.GaussianBlur(chica, (0, 0), 15), 0.45, 0)
        return cv2.add(img, cv2.resize(halo, (ANCHO, CORTE)))


# ---------- panel inferior: este mismo archivo, escribiendose ----------
REGLAS = re.compile(
    r"(?P<com>#.*)|(?P<cad>\"[^\"]*\")|(?P<num>\b\d[\d.]*\b)|"
    r"(?P<cla>\b(?:def|class|for|in|return|if|else|elif|import|from|with|as|lambda|self)\b)|"
    r"(?P<fun>\b\w+(?=\())")
TONOS = {"com": (92, 110, 122), "cad": (240, 190, 120), "num": (245, 150, 110),
         "cla": (200, 130, 245), "fun": (105, 200, 240)}
ETAPAS = [(0.0, "def eje", "creciendo tallo"), (2.4, "def petalos", "escribiendo petalos"),
          (4.8, "    def puntos", "floreciendo"), (8.4, "    def dibujar", "soltando caracteres"),
          (11.6, "        # luz", "iluminando")]


def panel(img, t, cuadro, puestos, total, fuente_codigo):
    d = ImageDraw.Draw(img)
    lineas = fuente_codigo
    k = max(i for i, e in enumerate(ETAPAS) if t >= e[0])
    t0, marca, estado = ETAPAS[k]
    base = next(i for i, l in enumerate(lineas) if l.startswith(marca))
    f, ch = fuente(18), fuente(18).getlength("M")
    d.rectangle([0, CORTE, ANCHO, ALTO], fill=(5, 9, 13))
    d.line([0, CORTE, ANCHO, CORTE], fill=(45, 58, 68), width=2)
    d.text((36, CORTE + 24), "rosa.py", font=fuente(23), fill=(220, 228, 232))
    d.text((ANCHO - 36, CORTE + 24), estado, font=fuente(23), fill=(90, 225, 140), anchor="ra")
    quedan = int((t - t0) * 150)          # caracteres ya tecleados
    visibles, n = [], base
    while quedan >= 0 and n < len(lineas):
        visibles.append((n, lineas[n][:quedan]))
        quedan -= max(len(lineas[n].strip()), 1) + 1
        n += 1
    y = CORTE + 82
    for j, (num, txt) in enumerate(visibles[-12:]):
        ultima = j == len(visibles[-12:]) - 1
        if ultima:
            d.rectangle([0, y - 3, ANCHO, y + 27], fill=(12, 34, 32))
        d.text((74, y), str(num + 1), font=f, fill=(70, 84, 94), anchor="ra")
        d.text((100, y), txt, font=f, fill=(205, 214, 220))
        for m in REGLAS.finditer(txt):
            d.text((100 + ch * m.start(), y), m.group(), font=f, fill=TONOS[m.lastgroup])
        if ultima:
            cx = 100 + ch * len(txt)
            d.rectangle([cx + 2, y, cx + 12, y + 23], fill=(90, 225, 140))
        y += 32
    y = ALTO - 58
    d.rectangle([36, y - 14, ANCHO - 36, y - 11], fill=(32, 42, 50))
    d.rectangle([36, y - 14, 36 + (ANCHO - 72) * min(cuadro + 1, TOTAL) / TOTAL, y - 11], fill=(235, 70, 130))
    d.text((36, y), f"cuadro {min(cuadro + 1, TOTAL):03d}/{TOTAL}", font=f, fill=(150, 162, 170))
    cuenta = f"{puestos:,} / {total:,} caracteres".replace(",", ".")
    d.text((ANCHO - 36, y), cuenta, font=f, fill=(150, 162, 170), anchor="ra")


def iniciar(texto, color):
    global ROSA, CODIGO
    cv2.setNumThreads(1)
    CODIGO = Path(__file__).read_text(encoding="utf-8").splitlines()
    ROSA = Rosa(texto or "".join(CODIGO), color)


def pintar(t):
    flor, puestos = ROSA.dibujar(t)
    todo = np.zeros((ALTO, ANCHO, 3), np.uint8)
    todo[:CORTE] = cv2.add(flor, (4, 5, 8, 0))
    img = Image.fromarray(todo)
    panel(img, t, int(t * FPS + 0.5), puestos, ROSA.n, CODIGO)
    return img


def hacer_cuadro(i):
    return pintar(i / FPS).tobytes()


def cuadro_vivo(t, alto):
    """Cuadro para la ventana, junto con lo que tardo en dibujarse."""
    inicio = time.perf_counter()
    img = np.asarray(pintar(t))
    img = cv2.resize(img, (round(alto * ANCHO / ALTO), alto), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), time.perf_counter() - inicio


def en_vivo(args, alto):
    """Varios procesos dibujan los proximos cuadros mientras la ventana los muestra."""
    n = max(1, min(cpu_count() - 1, 8))
    nombre = "Rosa digital"
    print("Armando la rosa... (R: repetir, Q o Esc: cerrar)")
    pool = Pool(n, initializer=iniciar, initargs=args)
    try:
        # mide la velocidad del equipo para que la animacion dure lo mismo en todos
        lentos = pool.starmap(cuadro_vivo, [(9.0, alto)] * (2 * n))
        fps = float(np.clip(0.8 * n / np.median([x[1] for x in lentos]), 5, FPS))
        cv2.namedWindow(nombre, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cola, t, turno = deque(), 0.0, time.perf_counter()
        while True:
            while len(cola) < 3 * n:
                cola.append(pool.apply_async(cuadro_vivo, (t, alto)))
                t += 1 / fps
            img, _ = cola.popleft().get()
            turno = max(turno + 1 / fps, time.perf_counter())
            cv2.imshow(nombre, img)
            espera = max(1, int((turno - time.perf_counter()) * 1000))
            tecla = cv2.waitKey(espera) & 0xFF
            if tecla in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(nombre, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla in (ord("r"), ord("R")):
                cola.clear()
                t = 0.0
    except KeyboardInterrupt:
        pass
    finally:
        pool.terminate()
        cv2.destroyAllWindows()


def main():
    a = argparse.ArgumentParser(description="Rosa 3D hecha de caracteres")
    a.add_argument("--texto", default="", help="frase con la que se escribe la rosa")
    a.add_argument("--color", default="255,34,92", help="color R,G,B de los petalos")
    a.add_argument("--alto", type=int, default=900, help="alto de la ventana en pixeles")
    a.add_argument("--video", action="store_true", help="guarda un mp4 en vez de abrir la ventana")
    a.add_argument("--salida", default="rosa.mp4", help="nombre del video")
    a.add_argument("--cuadro", type=int, help="guarda solo este cuadro como PNG")
    o = a.parse_args()
    args = (o.texto, [int(c) for c in o.color.split(",")])
    if o.cuadro is not None:
        iniciar(*args)
        Image.frombytes("RGB", (ANCHO, ALTO), hacer_cuadro(o.cuadro)).save(f"cuadro_{o.cuadro}.png")
        return
    if not o.video:
        en_vivo(args, o.alto)
        return
    if not shutil.which("ffmpeg"):
        raise SystemExit("Para guardar el video hay que instalar ffmpeg")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{ANCHO}x{ALTO}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", o.salida],
        stdin=subprocess.PIPE)
    with Pool(initializer=iniciar, initargs=args) as pool:
        for i, datos in enumerate(pool.imap(hacer_cuadro, range(TOTAL))):
            ff.stdin.write(datos)
            print(f"\rcuadro {i + 1}/{TOTAL}", end="", flush=True)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg fallo")
    print(f"\nListo: {o.salida}")


if __name__ == "__main__":
    main()
