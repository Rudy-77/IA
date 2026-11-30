import os
import csv
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pygame
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# Ventana base y factor de escala
BASE_W, BASE_H = 1080, 720
EXTRA_SCALE = 1.1

N_PELOTAS = 3

# Acción 0 = quieto, 1..8 = las 8 direcciones en sentido horario empezando arriba
DIRS = [(0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]


def accion_a_dirs(accion: int) -> Tuple[int, int]:
    return DIRS[int(accion)]


def dirs_a_accion(dx: int, dy: int) -> int:
    return DIRS.index((dx, dy))


@dataclass
class Sample:
    jugador_x: float
    jugador_y: float
    ball1_dx: float
    ball1_dy: float
    ball1_vx: float
    ball1_vy: float
    ball1_dist: float
    ball2_dx: float
    ball2_dy: float
    ball2_vx: float
    ball2_vy: float
    ball2_dist: float
    ball3_dx: float
    ball3_dy: float
    ball3_vx: float
    ball3_vy: float
    ball3_dist: float
    rojo_dx: float
    rojo_dy: float
    rojo_dist: float
    move_dx: int
    move_dy: int
    accion: int


def columnas_entrada(n_pelotas: int) -> List[str]:
    cols = ["jugador_x", "jugador_y"]
    for i in range(1, n_pelotas + 1):
        cols += [f"ball{i}_{c}" for c in ("dx", "dy", "vx", "vy", "dist")]
    return cols + ["rojo_dx", "rojo_dy", "rojo_dist"]


class Pelota:
    def __init__(self, rect: pygame.Rect, vx: float, vy: float) -> None:
        self.rect = rect
        self.x, self.y = float(rect.x), float(rect.y)
        self.vx, self.vy = vx, vy


class Juego:
    def __init__(self) -> None:
        pygame.init()

        self._flags = 0
        self._fullscreen = False

        start_w = BASE_W
        start_h = BASE_H
        self.pantalla = pygame.display.set_mode((start_w, start_h), self._flags)
        pygame.display.set_caption("Juego: Esquivar en el centro")

        # Colores
        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)
        self.ROJO = (220, 40, 40)

        # Estado global
        self.corriendo = True
        self.modo_auto = False

        # Datos / modelo
        self.datos: List[Sample] = []
        self.modelos = {}
        self.modelo_auto = "mlp"
        self.cols: List[str] = []
        self.modelo_entrenado = False

        self.n_pelotas = N_PELOTAS
        self.golpes = 0
        self.invulnerable = 0

        self.w, self.h = start_w, start_h
        self.scale = 1.0
        self.current_frame = 0
        self.frame_speed = 8
        self.frame_count = 0

        self._apply_resolution(start_w, start_h)
        self._reset_estado_juego()

    # ----------------- resolución / assets -----------------
    def _apply_resolution(self, w: int, h: int) -> None:
        self.w, self.h = int(w), int(h)

        self.scale = min(self.w / BASE_W, self.h / BASE_H) * EXTRA_SCALE
        self.scale = max(1.0, self.scale)

        self.player_size = (int(32 * self.scale), int(48 * self.scale))
        self.ball_size = (int(26 * self.scale), int(26 * self.scale))
        self.rojo_radio = int(16 * self.scale)

        self.vel_jugador = 6 * self.scale
        self.vel_rojo = 2.6 * self.scale

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))

        self._cargar_assets()

    def _cargar_assets(self) -> None:
        def safe_load(path: str, size: Tuple[int, int], fallback_color=(200, 200, 200, 255)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except Exception:
                surf = pygame.Surface(size, pygame.SRCALPHA)
                surf.fill(fallback_color)
                return surf

        base = os.path.dirname(__file__)
        self.jugador_frames = [
            safe_load(os.path.join(base, "assets/sprites/mono_frame_1.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_2.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_3.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_4.png"), self.player_size),
        ]
        self.pelota_img = safe_load(
            os.path.join(base, "assets/sprites/purple_ball.png"),
            self.ball_size,
            (160, 120, 255, 255),
        )
        self.fondo_img = safe_load(
            os.path.join(base, "assets/game/fondo_cuarto.jpg"),
            (self.w, self.h),
            (40, 40, 40, 255),
        )

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            w = info.current_w or self.w
            h = info.current_h or self.h
            self.pantalla = pygame.display.set_mode((w, h), pygame.FULLSCREEN)
            self._apply_resolution(w, h)
        else:
            self.pantalla = pygame.display.set_mode((BASE_W, BASE_H), self._flags)
            self._apply_resolution(BASE_W, BASE_H)
        self._reset_estado_juego()

    # ----------------- estado juego -----------------
    def _centrar_jugador(self) -> None:
        self.jugador = pygame.Rect(0, 0, self.player_size[0], self.player_size[1])
        self.jugador.center = (self.w // 2, self.h // 2)
        self.jx, self.jy = float(self.jugador.x), float(self.jugador.y)

    def _reset_rojo(self) -> None:
        # pongo al rojo en la esquina más lejana al jugador
        esquinas = [(40, 40), (self.w - 40, 40), (40, self.h - 40), (self.w - 40, self.h - 40)]
        cx, cy = self.jugador.center
        self.rojo_x, self.rojo_y = max(esquinas, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)

    def _crear_pelotas(self) -> None:
        self.pelotas: List[Pelota] = []
        for i in range(self.n_pelotas):
            x = random.choice([self.w * 0.15, self.w * 0.85]) + random.uniform(-40, 40)
            y = random.uniform(self.h * 0.1, self.h * 0.9)
            ang = random.uniform(0, 2 * math.pi)
            vel = random.uniform(4, 7) * self.scale
            rect = pygame.Rect(int(x), int(y), self.ball_size[0], self.ball_size[1])
            self.pelotas.append(Pelota(rect, vel * math.cos(ang), vel * math.sin(ang)))

    def _reset_estado_juego(self) -> None:
        self._centrar_jugador()
        self._reset_rojo()
        self._crear_pelotas()
        self.golpes = 0
        self.invulnerable = 0
        self.move_dx, self.move_dy = 0, 0

    def _reset_modelo(self) -> None:
        self.modelos = {}
        self.cols = []
        self.modelo_entrenado = False

    # ----------------- export -----------------
    def exportar_datos_csv(self) -> str:
        if not self.datos:
            return "No hay datos para exportar."

        base = os.path.dirname(__file__)
        ruta = os.path.join(base, "datos_esquivar.csv")
        columnas = columnas_entrada(self.n_pelotas) + ["move_dx", "move_dy", "accion"]

        try:
            with open(ruta, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(columnas)
                for s in self.datos:
                    writer.writerow([getattr(s, c) for c in columnas])
        except Exception as e:
            return f"Error al guardar CSV: {e}"

        return f"CSV guardado en datos_esquivar.csv ({len(self.datos)} filas)."

    # ----------------- movimiento -----------------
    def mover_jugador(self, dx: int, dy: int) -> None:
        if dx and dy:
            paso = self.vel_jugador / math.sqrt(2)
        else:
            paso = self.vel_jugador
        self.jx = min(max(0.0, self.jx + dx * paso), self.w - self.jugador.width)
        self.jy = min(max(0.0, self.jy + dy * paso), self.h - self.jugador.height)
        self.jugador.x, self.jugador.y = int(self.jx), int(self.jy)

    def mover_pelotas(self) -> None:
        for p in self.pelotas:
            p.x += p.vx
            p.y += p.vy
            if p.x <= 0 or p.x >= self.w - p.rect.width:
                p.vx = -p.vx
                p.x = min(max(0.0, p.x), self.w - p.rect.width)
            if p.y <= 0 or p.y >= self.h - p.rect.height:
                p.vy = -p.vy
                p.y = min(max(0.0, p.y), self.h - p.rect.height)
            p.rect.x, p.rect.y = int(p.x), int(p.y)

    def mover_rojo(self) -> None:
        cx, cy = self.jugador.center
        ddx, ddy = cx - self.rojo_x, cy - self.rojo_y
        dist = math.hypot(ddx, ddy)
        if dist > 0:
            self.rojo_x += self.vel_rojo * ddx / dist
            self.rojo_y += self.vel_rojo * ddy / dist

    def revisar_golpes(self) -> None:
        if self.invulnerable > 0:
            self.invulnerable -= 1
            return
        cx, cy = self.jugador.center
        golpe = any(self.jugador.colliderect(p.rect) for p in self.pelotas)
        if math.hypot(cx - self.rojo_x, cy - self.rojo_y) < self.rojo_radio + self.jugador.width // 2:
            golpe = True
        if golpe:
            self.golpes += 1
            self._centrar_jugador()
            self._reset_rojo()
            self.invulnerable = 45

    # ----------------- datos / ML -----------------
    def construir_sample(self, move_dx: int, move_dy: int) -> Sample:
        cx, cy = self.jugador.center
        b = []
        for p in self.pelotas:
            bx, by = p.rect.center
            b.append((bx - cx, by - cy, p.vx, p.vy, math.hypot(bx - cx, by - cy)))
        # las pelotas que no existen quedan en 0 y no se usan como entrada
        while len(b) < 3:
            b.append((0.0, 0.0, 0.0, 0.0, 0.0))
        rdx, rdy = self.rojo_x - cx, self.rojo_y - cy
        return Sample(
            jugador_x=float(cx), jugador_y=float(cy),
            ball1_dx=b[0][0], ball1_dy=b[0][1], ball1_vx=b[0][2], ball1_vy=b[0][3], ball1_dist=b[0][4],
            ball2_dx=b[1][0], ball2_dy=b[1][1], ball2_vx=b[1][2], ball2_vy=b[1][3], ball2_dist=b[1][4],
            ball3_dx=b[2][0], ball3_dy=b[2][1], ball3_vx=b[2][2], ball3_vy=b[2][3], ball3_dist=b[2][4],
            rojo_dx=rdx, rojo_dy=rdy, rojo_dist=math.hypot(rdx, rdy),
            move_dx=move_dx, move_dy=move_dy, accion=dirs_a_accion(move_dx, move_dy),
        )

    def entrenar_modelo(self) -> Tuple[bool, str]:
        if len(self.datos) < 200:
            return False, "Necesitas más datos (>= 200). Juega en MANUAL."
        # las columnas de la respuesta no entran como entradas
        self.cols = columnas_entrada(self.n_pelotas)
        X = np.array([[getattr(s, c) for c in self.cols] for s in self.datos])
        y = np.array([s.accion for s in self.datos])
        if len(set(y)) < 2:
            return False, "Solo hay una acción en los datos. Muévete más en MANUAL."
        # estratifico solo si cada clase tiene al menos 2 muestras
        _, cuentas = np.unique(y, return_counts=True)
        estrat = y if cuentas.min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=estrat
        )

        scaler = StandardScaler()
        mlp = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
        )
        mlp.fit(scaler.fit_transform(X_train), y_train)
        acc_mlp = mlp.score(scaler.transform(X_test), y_test)

        arbol = DecisionTreeClassifier(max_depth=12, random_state=42)
        arbol.fit(X_train, y_train)
        acc_arbol = arbol.score(X_test, y_test)

        # frames seguidos son casi iguales, así que también pruebo con el último 20 % sin mezclar
        k = int(len(y) * 0.8)
        sc_b = StandardScaler().fit(X[:k])
        mlp_b = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
        mlp_b.fit(sc_b.transform(X[:k]), y[:k])
        arbol_b = DecisionTreeClassifier(max_depth=12, random_state=42).fit(X[:k], y[:k])
        bl_mlp = mlp_b.score(sc_b.transform(X[k:]), y[k:])
        bl_arbol = arbol_b.score(X[k:], y[k:])

        self.modelos = {"mlp": (scaler, mlp), "arbol": (None, arbol)}
        self.modelo_entrenado = True
        return True, (f"MLP: exactitud test = {acc_mlp:.3f} (en bloques {bl_mlp:.3f})\n"
                      f"Árbol: exactitud test = {acc_arbol:.3f} (en bloques {bl_arbol:.3f})")

    def decision_auto(self) -> Tuple[int, int]:
        if not self.modelo_entrenado:
            return 0, 0
        # armo las entradas igual que al entrenar, mismo orden de columnas
        s = self.construir_sample(0, 0)
        X = np.array([[getattr(s, c) for c in self.cols]])
        scaler, modelo = self.modelos[self.modelo_auto]
        if scaler is not None:
            X = scaler.transform(X)
        return accion_a_dirs(int(modelo.predict(X)[0]))

    # ----------------- menú -----------------
    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        titulo = self.fuente.render("MENÚ", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(60 * self.scale)))

        opciones = [
            "M - Manual (agrega datos al dataset)",
            "A - Auto (usa el modelo elegido; sin modelo se queda quieto)",
            "D - Reiniciar dataset (borra datos y modelo)",
            "R - Elegir modelo del auto (red / árbol)",
            "T - Entrenar modelo",
            "C - Exportar datos a CSV",
            "F - Fullscreen (toggle)",
            "Q - Salir",
        ]
        x0 = int(80 * self.scale)
        y = int(140 * self.scale)
        line_h = self.fuente.get_linesize()
        pad = max(6, int(6 * self.scale))
        for op in opciones:
            t = self.fuente.render(op, True, self.BLANCO)
            self.pantalla.blit(t, (x0, y))
            y += line_h + pad

        y += int(8 * self.scale)
        estado = [
            f"Memoria: {len(self.datos)} | Modelo: {'sí' if self.modelo_entrenado else 'no'} | Pelotas: {self.n_pelotas}",
            f"Modelo en auto: {'Red neuronal (MLP)' if self.modelo_auto == 'mlp' else 'Árbol de decisión'}",
            f"Resolución: {self.w}x{self.h} | scale≈{self.scale:.2f}",
        ]
        for line in estado:
            t = self.fuente_chica.render(line, True, self.GRIS)
            self.pantalla.blit(t, (x0, y))
            y += self.fuente_chica.get_linesize()

        if msg:
            for i, linea in enumerate(msg.split("\n")):
                mm = self.fuente_chica.render(linea, True, self.AMARILLO)
                self.pantalla.blit(mm, (x0, y + int(12 * self.scale) + i * self.fuente_chica.get_linesize()))

        pygame.display.flip()

    def mostrar_menu(self, msg: str = "") -> None:
        esperando = True
        while esperando and self.corriendo:
            self._dibujar_menu(msg)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                    break
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
                        # M ya no borra los datos: se acumulan entre partidas
                        self.modo_auto = False
                        self._reset_estado_juego()
                        esperando = False
                        break
                    if e.key == pygame.K_a:
                        if not self.modelo_entrenado:
                            msg = "Primero entrena el modelo (T) en esta sesión."
                        else:
                            self.modo_auto = True
                            self._reset_estado_juego()
                            esperando = False
                            break
                    if e.key == pygame.K_t:
                        ok, info = self.entrenar_modelo()
                        msg = info if ok else f"Error: {info}"
                    if e.key == pygame.K_d:
                        self.datos.clear()
                        self._reset_modelo()
                        msg = "Dataset y modelo reiniciados."
                    if e.key == pygame.K_r:
                        self.modelo_auto = "arbol" if self.modelo_auto == "mlp" else "mlp"
                    if e.key == pygame.K_c:
                        msg = self.exportar_datos_csv()
                    if e.key == pygame.K_f:
                        self._toggle_fullscreen()
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False
                        return

    # ----------------- render / loop -----------------
    def _leer_teclas(self) -> Tuple[int, int]:
        k = pygame.key.get_pressed()
        dx = (k[pygame.K_RIGHT] or k[pygame.K_d]) - (k[pygame.K_LEFT] or k[pygame.K_a])
        dy = (k[pygame.K_DOWN] or k[pygame.K_s]) - (k[pygame.K_UP] or k[pygame.K_w])
        return int(dx), int(dy)

    def _update_frame(self) -> None:
        self.pantalla.blit(self.fondo_img, (0, 0))

        if self.move_dx or self.move_dy:
            self.frame_count += 1
            if self.frame_count >= self.frame_speed:
                self.current_frame = (self.current_frame + 1) % len(self.jugador_frames)
                self.frame_count = 0

        # parpadeo mientras soy invulnerable
        if self.invulnerable % 6 < 3:
            self.pantalla.blit(self.jugador_frames[self.current_frame], (self.jugador.x, self.jugador.y))
        for p in self.pelotas:
            self.pantalla.blit(self.pelota_img, (p.rect.x, p.rect.y))
        pygame.draw.circle(self.pantalla, self.ROJO, (int(self.rojo_x), int(self.rojo_y)), self.rojo_radio)

        modo = f"AUTO-{self.modelo_auto.upper()}" if self.modo_auto else "MANUAL"
        txt = self.fuente_chica.render(f"{modo} | golpes={self.golpes}", True, self.AMARILLO)
        self.pantalla.blit(txt, (10, 10))

    def loop(self) -> None:
        reloj = pygame.time.Clock()
        self.mostrar_menu()

        while self.corriendo:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_q:
                        self.corriendo = False
                    elif e.key in (pygame.K_ESCAPE, pygame.K_p):
                        self._reset_estado_juego()
                        self.mostrar_menu()
                    elif e.key == pygame.K_f:
                        self._toggle_fullscreen()

            if not self.corriendo:
                break

            if self.modo_auto:
                self.move_dx, self.move_dy = self.decision_auto()
            else:
                self.move_dx, self.move_dy = self._leer_teclas()
                # guardo el frame con la acción que tomé en él
                self.datos.append(self.construir_sample(self.move_dx, self.move_dy))

            self.mover_jugador(self.move_dx, self.move_dy)
            self.mover_pelotas()
            self.mover_rojo()
            self.revisar_golpes()

            self._update_frame()
            pygame.display.flip()
            reloj.tick(45)

        pygame.quit()


def main() -> None:
    Juego().loop()


if __name__ == "__main__":
    main()
