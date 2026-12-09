"""Interface Pygame estilo Rhythm Arcade, desacoplada de PDS, motor e Runtime.

Consome somente `GameState` (src.contracts) por composição (`obter_estado`)
e envia intenções via `enviar_pedido` (`RequestKind`). Não importa `runtime`,
`audio_capture`, `pitch`, `music` ou `midi_karaoke`, não recalcula score/cents/combo
e não espera cálculo na thread principal.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
import random
import time
from typing import Callable

import pygame

from src.theme import (ANIM, FONTES, THEME, aproximar, ease_in_out_cubic, ease_out_back,
                       ease_out_cubic, lerp, lerp_cor, limitar)
from src.contracts import (ACTIVE_PHASES, TERMINAL_PHASES, Category, GameState,
                           LyricPhrase, Phase, RankingEntry, RequestKind,
                           SummaryKind, TechnicalValidity)


NOMES_NOTAS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_TOM_CIFRAS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_TOM_SOLFEJO = ("Dó", "Dó#", "Ré", "Mib", "Mi", "Fá", "Fá#", "Sol", "Láb", "Lá", "Sib", "Si")
NOTAS_ACIDENTADAS = frozenset({1, 3, 6, 8, 10})


def _rotulo_tom(key_base: tuple[int, bool] | None, shift: int = 0, *, curto: bool = False) -> str:
    pc_base, is_minor = key_base if key_base is not None else (0, False)
    pc = (int(pc_base) + int(shift)) % 12
    suf_c = "m" if is_minor else ""
    suf_s = " m" if is_minor else ""
    if curto:
        return f"{_TOM_CIFRAS[pc]}{suf_c}"
    return f"{_TOM_CIFRAS[pc]}{suf_c} ({_TOM_SOLFEJO[pc]}{suf_s})"




def rotulo_nota(midi: int | None) -> str:
    if midi is None:
        return "--"
    return f"{NOMES_NOTAS[midi % 12]}{midi // 12 - 1}"


def _hz_para_midi_visual(f0_hz: float, a4_hz: float) -> float:
    """Mapeamento log-frequência estritamente visual."""
    return 69.0 + 12.0 * math.log2(f0_hz / a4_hz)


def _formatar_tempo(segundos: float) -> str:
    s = max(0, int(segundos))
    return f"{s // 60:02d}:{s % 60:02d}"


def _truncar_texto(fonte: pygame.font.Font, texto: str, max_largura: int) -> str:
    if fonte.size(texto)[0] <= max_largura:
        return texto
    elipse = "..."
    curto = texto
    while len(curto) > 1 and fonte.size(curto + elipse)[0] > max_largura:
        curto = curto[:-1]
    return curto.rstrip() + elipse


def _poligono_chanfrado(rect: pygame.Rect, corte: int = 12) -> list[tuple[int, int]]:
    c = min(corte, rect.width // 3, rect.height // 3)
    x0, y0, x1, y1 = rect.left, rect.top, rect.right, rect.bottom
    return [
        (x0 + c, y0), (x1, y0), (x1, y1 - c),
        (x1 - c, y1), (x0, y1), (x0, y0 + c),
    ]


def _poligono_inclinado(rect: pygame.Rect, skew: int = 12,
                        *, esquerda_reta: bool = False, direita_reta: bool = False) -> list[tuple[int, int]]:
    """Polígono inclinado estilo osu!lazer (paralelogramo ou cunha lateral)."""
    s = min(skew, max(0, rect.width // 4))
    xl_top = rect.left if esquerda_reta else rect.left + s
    xl_bot = rect.left
    xr_top = rect.right
    xr_bot = rect.right if direita_reta else rect.right - s
    return [(xl_top, rect.top), (xr_top, rect.top), (xr_bot, rect.bottom), (xl_bot, rect.bottom)]


def _cor_grade(grade: str) -> tuple[int, int, int]:
    return {
        "SS": THEME.gold,
        "S+": THEME.gold,
        "S": THEME.cyan,
        "A": THEME.neon_green,
        "B": THEME.amber,
        "C": THEME.coral,
    }.get(grade.upper(), THEME.text_muted)


def _poligono_hexagono(cx: int, cy: int, r: int) -> list[tuple[int, int]]:
    return [
        (int(cx + r * math.cos(math.radians(60 * k - 30))),
         int(cy + r * math.sin(math.radians(60 * k - 30))))
        for k in range(6)
    ]


def _pontos_estrela(cx: int, cy: float, r_ext: float, r_int: float) -> list[tuple[int, int]]:
    pts = []
    for k in range(10):
        ang = math.radians(-90 + k * 36)
        r = r_ext if k % 2 == 0 else r_int
        pts.append((int(cx + r * math.cos(ang)), int(cy + r * math.sin(ang))))
    return pts


def _cor_faixa(nome: str) -> tuple[int, int, int]:
    idx = hashlib.sha1(nome.encode("utf-8", "ignore")).digest()[0] % len(THEME.track_palette)
    return THEME.track_palette[idx]


def _separar_titulo_artista(nome: str) -> tuple[str, str]:
    for sep in (" — ", " - "):
        if sep in nome:
            a, b = nome.split(sep, 1)
            return b.strip(), a.strip()
    return nome, "Catálogo"


@dataclass
class _Botao:
    rect: pygame.Rect
    texto: str
    acao: RequestKind
    payload: int | str | None = None


@dataclass
class _AcaoLocal:
    rect: pygame.Rect
    acao: str
    payload: int | None = None


@dataclass
class _Particula:
    x: float
    y: float
    vx: float
    vy: float
    vida: float
    vida_max: float
    cor: tuple[int, int, int]
    raio: float


class InterfaceKaraoke:
    """Thread principal Pygame: desenha o último `GameState` e emite pedidos."""

    def __init__(
        self,
        obter_estado: Callable[[], GameState],
        enviar_pedido: Callable[[RequestKind], object],
        *,
        largura: int = 1200,
        altura: int = 740,
        fps: int = 60,
        tuning_a4_hz: float = 440.0,
        midi_min: int = 40,
        midi_max: int = 83,
        salto_s: float = 256 / 16_000,
        titulo: str = "Karaoke Arcade PDS",
    ) -> None:
        self._obter_estado = obter_estado
        self._enviar_pedido = enviar_pedido
        self.largura = int(largura)
        self.altura = int(altura)
        self.fps = int(fps)
        self.tuning_a4_hz = float(tuning_a4_hz)
        self.midi_min = int(midi_min)
        self.midi_max = int(midi_max)
        self.salto_s = float(salto_s)
        self.titulo = titulo
        self._janela_passado_s = 2.4
        self._janela_futuro_s = 2.8
        self._botoes: list[_Botao] = []
        self._botoes_locais: list[_AcaoLocal] = []
        self._fontes: dict[str, pygame.font.Font] = {}
        self._tela: pygame.Surface | None = None
        self._fundo_cache: tuple[tuple[int, int], pygame.Surface] | None = None
        self._capas_orig: dict[str, pygame.Surface | None] = {}
        self._capas_cache: dict[tuple[str, int, int], pygame.Surface | None] = {}
        self._capas_banner_cache: dict[tuple[str, int, int], pygame.Surface | None] = {}

        # Estado local do menu osu!lazer (entrada de nome, busca e abas de ranking).
        self._editando_nome: bool = False
        self._nome_buffer: str = ""
        self._editando_busca: bool = False
        self._busca_texto: str = ""
        self._ranking_global: bool = False

        # Estado estritamente visual para suavidade sem tremor entre quadros.
        self._sessao_visual: str | None = None
        self._t_visual: float | None = None
        self._faixa_fixa: tuple[tuple[int, ...], tuple[int, int]] | None = None
        self._oitava_sessao: float | None = None
        self._particulas: list[_Particula] = []
        self._ultimo_tick_part: float = time.perf_counter()
        self._fase_efeito: float = 0.0

        # Animações baseadas em dt (somente camada visual; nunca bloqueiam o loop).
        self._agora: Callable[[], float] = time.perf_counter
        self._t_ultimo: float | None = None
        self._dt: float = 0.0
        self._pos_destaque: float | None = None     # índice (float) do destaque do seletor
        self._pos_scroll: float | None = None       # índice (float) do topo da lista
        self._sel_anim: int | None = None           # música cujo detalhe está animando
        self._detalhe_t0: float = -10.0
        self._grupo_tela: str | None = None
        self._snapshot: pygame.Surface | None = None
        self._ultimo_quadro: pygame.Surface | None = None
        self._transicao_t0: float = -10.0
        self._transicao_dir: int = 1
        self._toque: tuple[pygame.Rect, float] | None = None
        self._confirmar_t0: float = -10.0
        self._rect_jogar: pygame.Rect | None = None
        self._hover: dict[str, float] = {}
        self._fb_chave: tuple[int | None, Category] | None = None
        self._fb_t0: float = -10.0
        self._combo_ant: int = 0
        self._combo_t0: float = -10.0
        self._cursor_xy: tuple[int, int] | None = None

    def _garantir_fontes(self) -> None:
        if self._fontes:
            return
        if not pygame.font.get_init():
            pygame.font.init()
        self._fontes = {
            nome: pygame.font.SysFont(familia, tamanho, bold=negrito, italic=italico)
            for nome, (familia, tamanho, negrito, italico) in FONTES.items()
        }

    def _carregar_capa_orig(self, caminho: str | None) -> pygame.Surface | None:
        if not caminho:
            return None
        if caminho not in self._capas_orig:
            try:
                img = pygame.image.load(caminho)
                if pygame.display.get_surface() is not None:
                    img = img.convert_alpha() if img.get_alpha() else img.convert()
                self._capas_orig[caminho] = img
            except Exception:
                self._capas_orig[caminho] = None
        return self._capas_orig[caminho]

    def _recortar_aspecto(self, orig: pygame.Surface, largura: int, altura: int) -> pygame.Surface:
        ow, oh = orig.get_size()
        if ow <= 0 or oh <= 0 or largura <= 0 or altura <= 0:
            return pygame.transform.smoothscale(orig, (max(1, largura), max(1, altura)))
        alvo_ratio = largura / altura
        orig_ratio = ow / oh
        if orig_ratio > alvo_ratio:
            cw = max(1, int(oh * alvo_ratio))
            rec = pygame.Rect((ow - cw) // 2, 0, cw, oh)
        else:
            ch = max(1, int(ow / alvo_ratio))
            rec = pygame.Rect(0, (oh - ch) // 2, ow, ch)
        return pygame.transform.smoothscale(orig.subsurface(rec), (largura, altura))

    def _obter_capa(self, caminho: str | None, largura: int, altura: int) -> pygame.Surface | None:
        if not caminho:
            return None
        chave = (caminho, largura, altura)
        if chave in self._capas_cache:
            return self._capas_cache[chave]
        orig = self._carregar_capa_orig(caminho)
        if orig is None:
            self._capas_cache[chave] = None
            return None
        escalada = self._recortar_aspecto(orig, largura, altura)
        self._capas_cache[chave] = escalada
        return escalada

    def _desenhar_capa(self, sup: pygame.Surface, rect: pygame.Rect, caminho: str | None,
                       cor_fallback: tuple[int, int, int], borda: tuple[int, int, int],
                       *, corte: int = 8, largura_borda: int = 1) -> None:
        img = self._obter_capa(caminho, rect.width, rect.height)
        if img is not None:
            sup.blit(img, rect.topleft)
            pygame.draw.rect(sup, borda, rect, width=largura_borda)
            return
        self._painel_chanfrado(sup, rect, (*cor_fallback, 235), borda, corte=corte, largura_borda=largura_borda)
        pygame.draw.circle(sup, THEME.bg_deep, rect.center, max(8, rect.width // 4))
        pygame.draw.circle(sup, cor_fallback, rect.center, max(3, rect.width // 10))

    def _desenhar_fundo(self, superficie: pygame.Surface, animado: bool = True) -> None:
        tamanho = superficie.get_size()
        w, h = tamanho
        if self._fundo_cache is None or self._fundo_cache[0] != tamanho:
            fundo = pygame.Surface(tamanho)
            fundo.fill(THEME.bg_stage)
            # Listras diagonais do fundo arcade.
            for x0 in range(-h, w, 90):
                pygame.draw.polygon(fundo, THEME.bg_stripe, [(x0, h), (x0 + 45, h),
                                                             (x0 + 45 + h // 2, 0), (x0 + h // 2, 0)])
            pygame.draw.rect(fundo, THEME.black, (0, 0, w, 6))
            if pygame.display.get_surface() is not None:
                fundo = fundo.convert()
            self._fundo_cache = (tamanho, fundo)
        superficie.blit(self._fundo_cache[1], (0, 0))

        if animado:
            self._fase_efeito += 0.035

    def executar(self) -> None:
        """Loop principal de UI; encerra de forma limpa ao fechar ou em CLOSED."""
        pygame.init()
        try:
            self._tela = pygame.display.set_mode((self.largura, self.altura), pygame.RESIZABLE)
            pygame.display.set_caption(self.titulo)
            self._garantir_fontes()
            relogio = pygame.time.Clock()
            executando = True
            while executando:
                estado = self._obter_estado()
                if estado.phase in (Phase.CLOSING, Phase.CLOSED):
                    break
                for evento in pygame.event.get():
                    if not self.processar_evento(evento, estado):
                        executando = False
                        break
                if not executando:
                    break
                self.desenhar(self._tela, estado)
                pygame.display.flip()
                relogio.tick(self.fps)
        finally:
            self._enviar_pedido(RequestKind.CLOSE)
            pygame.quit()

    def _emitir(self, acao: RequestKind, payload: int | str | None = None) -> None:
        if payload is None:
            self._enviar_pedido(acao)
        else:
            self._enviar_pedido(acao, payload=payload)

    def _confirmar_nome(self) -> None:
        nome = " ".join(self._nome_buffer.strip().split())[:24]
        self._editando_nome = False
        if nome:
            self._emitir(RequestKind.SET_PLAYER_NAME, nome)

    def _executar_acao_local(self, local: _AcaoLocal, estado: GameState) -> None:
        if local.acao == "edit_name":
            if self._editando_nome:
                self._confirmar_nome()
            else:
                self._editando_busca = False
                self._editando_nome = True
                self._nome_buffer = estado.player_name or "Jogador"
        elif local.acao == "edit_search":
            if self._editando_nome:
                self._confirmar_nome()
            self._editando_busca = True
        elif local.acao == "clear_search":
            self._busca_texto = ""
            self._editando_busca = False
        elif local.acao == "tab_song":
            self._ranking_global = False
        elif local.acao == "tab_global":
            self._ranking_global = True
        elif local.acao == "random_song" and estado.songs:
            opcoes = [i for i in range(len(estado.songs)) if i != estado.selected_song_index]
            escolhida = random.choice(opcoes or [0])
            self._emitir(RequestKind.SELECT_SONG, escolhida)

    def processar_evento(self, evento: pygame.event.Event, estado: GameState) -> bool:
        """Processa um evento Pygame; retorna False para sair do loop."""
        if evento.type == pygame.QUIT:
            self._emitir(RequestKind.CLOSE)
            return False
        if evento.type == pygame.VIDEORESIZE:
            self.largura = max(640, int(evento.w))
            self.altura = max(480, int(evento.h))
            return True
        if evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
            for local in self._botoes_locais:
                if local.rect.collidepoint(evento.pos):
                    self._registrar_toque(local.rect)
                    self._executar_acao_local(local, estado)
                    return True
            if self._editando_nome:
                self._confirmar_nome()
            if self._editando_busca:
                self._editando_busca = False
            for botao in self._botoes:
                if botao.rect.collidepoint(evento.pos):
                    self._registrar_toque(botao.rect)
                    if botao.acao is RequestKind.START:
                        self._confirmar_t0 = self._agora()
                    self._emitir(botao.acao, botao.payload)
                    return botao.acao is not RequestKind.CLOSE
        if evento.type == pygame.KEYDOWN:
            return self._processar_tecla(evento.key, estado, getattr(evento, "unicode", ""))
        return True

    def _processar_tecla(self, tecla: int, estado: GameState, texto: str = "") -> bool:
        fase = estado.phase
        if fase is Phase.IDLE and (self._editando_nome or self._editando_busca):
            if self._editando_nome:
                if tecla in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self._confirmar_nome()
                elif tecla == pygame.K_ESCAPE:
                    self._editando_nome = False
                elif tecla == pygame.K_BACKSPACE:
                    self._nome_buffer = self._nome_buffer[:-1]
                elif texto and texto.isprintable() and texto not in "\r\n\t" and len(self._nome_buffer) < 24:
                    self._nome_buffer += texto
                return True
            if self._editando_busca:
                if tecla in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self._editando_busca = False
                elif tecla == pygame.K_ESCAPE:
                    self._busca_texto = ""
                    self._editando_busca = False
                elif tecla == pygame.K_BACKSPACE:
                    self._busca_texto = self._busca_texto[:-1]
                elif texto and texto.isprintable() and texto not in "\r\n\t" and len(self._busca_texto) < 32:
                    self._busca_texto += texto
                return True

        if tecla == pygame.K_q and fase not in ACTIVE_PHASES:
            self._emitir(RequestKind.CLOSE)
            return False
        if tecla == pygame.K_ESCAPE:
            if fase in ACTIVE_PHASES:
                self._emitir(RequestKind.CANCEL)
                return True
            self._emitir(RequestKind.CLOSE)
            return False
        if fase is Phase.IDLE and tecla == pygame.K_n:
            self._editando_busca = False
            self._editando_nome = True
            self._nome_buffer = estado.player_name or "Jogador"
            return True
        if fase is Phase.IDLE and tecla == pygame.K_TAB:
            self._ranking_global = not self._ranking_global
            return True
        if fase is Phase.IDLE and texto == "/":
            self._editando_nome = False
            self._editando_busca = True
            return True
        if fase is Phase.IDLE and tecla in (pygame.K_UP, pygame.K_w):
            self._emitir(RequestKind.PREV_SONG)
            return True
        if fase is Phase.IDLE and tecla in (pygame.K_DOWN, pygame.K_s):
            self._emitir(RequestKind.NEXT_SONG)
            return True
        if fase is Phase.IDLE and tecla in (pygame.K_LEFT, pygame.K_a, pygame.K_RIGHT, pygame.K_d):
            ordem = ("facil", "medio", "dificil")
            idx_d = ordem.index(estado.difficulty) if estado.difficulty in ordem else 1
            passo = -1 if tecla in (pygame.K_LEFT, pygame.K_a) else 1
            self._emitir(RequestKind.SET_DIFFICULTY, (idx_d + passo) % 3)
            return True
        if fase is Phase.IDLE and tecla in (pygame.K_1, pygame.K_2, pygame.K_3):
            self._emitir(RequestKind.SET_DIFFICULTY, tecla - pygame.K_1)
            return True
        if fase is Phase.IDLE and tecla in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._emitir(RequestKind.SET_KEY_SHIFT, max(-6, estado.key_shift - 1))
            return True
        if fase is Phase.IDLE and tecla in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self._emitir(RequestKind.SET_KEY_SHIFT, min(6, estado.key_shift + 1))
            return True
        if fase is Phase.IDLE and tecla in (pygame.K_0, pygame.K_KP0):
            self._emitir(RequestKind.SET_KEY_SHIFT, 0)
            return True
        if fase is Phase.IDLE and tecla == pygame.K_g:
            self._emitir(RequestKind.TOGGLE_GUIDE)
            return True
        if fase is Phase.IDLE and tecla == pygame.K_c:
            self._emitir(RequestKind.CALIBRATE_LATENCY)
            return True
        if tecla in (pygame.K_SPACE, pygame.K_RETURN):
            if fase is Phase.IDLE:
                self._confirmar_t0 = self._agora()
                if self._rect_jogar is not None:
                    self._registrar_toque(self._rect_jogar)
                self._emitir(RequestKind.START)
            elif fase in TERMINAL_PHASES:
                self._emitir(RequestKind.RETRY)
        elif tecla == pygame.K_r and fase in TERMINAL_PHASES:
            self._emitir(RequestKind.RETRY)
        elif tecla == pygame.K_m and fase in TERMINAL_PHASES and estado.songs:
            self._emitir(RequestKind.SELECT_SONG, estado.selected_song_index)
        return True

    # ------------------------------------------------------------ desenho base
    def desenhar(self, superficie: pygame.Surface, estado: GameState) -> None:
        """Desenha um quadro completo a partir de um único `GameState` imutável."""
        self._garantir_fontes()
        self.largura, self.altura = superficie.get_size()
        agora = self._agora()
        self._dt = 0.0 if self._t_ultimo is None else limitar(agora - self._t_ultimo, 0.0, ANIM.max_dt)
        self._t_ultimo = agora
        self._botoes = []
        self._botoes_locais = []
        if estado.phase is not Phase.IDLE:
            self._editando_nome = False
            self._editando_busca = False

        grupo = ("menu" if estado.phase is Phase.IDLE
                 else "resultado" if estado.phase in TERMINAL_PHASES else "jogo")
        if self._grupo_tela is not None and grupo != self._grupo_tela:
            # Troca de tela: a nova tela já é desenhada neste quadro (estado/áudio não esperam);
            # o quadro anterior só é varrido visualmente por cima durante `transicao_s`.
            self._snapshot = self._ultimo_quadro
            self._ultimo_quadro = None
            self._transicao_t0 = agora
            self._transicao_dir = 1 if grupo == "jogo" else -1
            self._hover.clear()
        self._grupo_tela = grupo

        if estado.phase is Phase.IDLE:
            self._sessao_visual = None
            self._t_visual = None
            self._particulas.clear()
            self._desenhar_inicio(superficie, estado)
        elif estado.phase in TERMINAL_PHASES:
            self._desenhar_fundo(superficie)
            self._particulas.clear()
            self._desenhar_resultado(superficie, estado)
        else:
            self._desenhar_fundo(superficie)
            self._desenhar_partida(superficie, estado)

        self._desenhar_toque(superficie, agora)
        self._desenhar_flash_confirmar(superficie, agora)
        if not self._desenhar_transicao(superficie, agora):
            # Guarda o quadro pronto para servir de origem da próxima transição.
            if self._ultimo_quadro is None or self._ultimo_quadro.get_size() != superficie.get_size():
                self._ultimo_quadro = pygame.Surface(superficie.get_size(), pygame.SRCALPHA)
            self._ultimo_quadro.blit(superficie, (0, 0))

    def _mouse_pos(self) -> tuple[int, int]:
        try:
            return pygame.mouse.get_pos() if pygame.display.get_surface() is not None else (-1, -1)
        except pygame.error:
            return (-1, -1)

    # ----------------------------------------------------- animações utilitárias
    def _hover_amt(self, chave: str, ativo: bool) -> float:
        """Hover suavizado 0..1 (aproximação exponencial por dt)."""
        if len(self._hover) > 256:
            self._hover.clear()
        v = aproximar(self._hover.get(chave, 0.0), 1.0 if ativo else 0.0, ANIM.taxa_hover, self._dt)
        self._hover[chave] = v
        return v

    def _registrar_toque(self, rect: pygame.Rect) -> None:
        self._toque = (rect.copy(), self._agora())

    def _toque_k(self, rect: pygame.Rect) -> float:
        """1 no instante do toque, decaindo a 0 em `toque_s` (apenas para `rect`)."""
        if self._toque is None or self._toque[0] != rect:
            return 0.0
        t = (self._agora() - self._toque[1]) / ANIM.toque_s
        return 0.0 if t < 0.0 or t >= 1.0 else 1.0 - ease_out_cubic(t)

    def _desenhar_toque(self, sup: pygame.Surface, agora: float) -> None:
        """Anel arcade que expande e some ao interagir com um botão."""
        if self._toque is None:
            return
        rect, t0 = self._toque
        t = (agora - t0) / ANIM.toque_s
        if t < 0.0 or t >= 1.0:
            self._toque = None
            return
        e = ease_out_cubic(t)
        folga = 8 + int(30 * e)
        camada = pygame.Surface(rect.inflate(2 * folga + 8, 2 * folga + 8).size, pygame.SRCALPHA)
        local = pygame.Rect(0, 0, rect.width + 2 * folga, rect.height + 2 * folga)
        local.center = camada.get_rect().center
        alfa = int(255 * (1.0 - e))
        pygame.draw.polygon(camada, (*THEME.yellow, alfa), _poligono_inclinado(local, THEME.skew_small),
                            width=max(2, int(6 * (1.0 - e))))
        sup.blit(camada, camada.get_rect(center=rect.center))

    def _desenhar_flash_confirmar(self, sup: pygame.Surface, agora: float) -> None:
        k = (agora - self._confirmar_t0) / ANIM.confirmar_s
        if k < 0.0 or k >= 1.0:
            return
        alfa = int(120 * (1.0 - ease_out_cubic(k)))
        flash = pygame.Surface(sup.get_size(), pygame.SRCALPHA)
        flash.fill((*THEME.yellow, alfa))
        sup.blit(flash, (0, 0))

    def _desenhar_transicao(self, sup: pygame.Surface, agora: float) -> bool:
        """Varredura diagonal arcade do quadro anterior (rápida, sem bloquear). True se ativa."""
        if self._snapshot is None:
            return False
        t = (agora - self._transicao_t0) / ANIM.transicao_s
        w, h = sup.get_size()
        if t >= 1.0 or self._snapshot.get_size() != (w, h):
            self._snapshot = None
            return False
        t = max(0.0, t)
        p = ease_in_out_cubic(t)
        sk = max(40, h // 6)
        if self._transicao_dir > 0:
            xe = lerp(-sk, w + sk, p)
            regiao = [(xe + sk, 0), (w, 0), (w, h), (xe - sk, h)]
        else:
            xe = lerp(w + sk, -sk, p)
            regiao = [(0, 0), (xe + sk, 0), (xe - sk, h), (0, h)]
        mascara = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.polygon(mascara, (255, 255, 255, 255), [(int(x), int(y)) for x, y in regiao])
        antigo = self._snapshot.copy()
        antigo.blit(mascara, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        sup.blit(antigo, (0, 0))
        for meia, cor in ((40, THEME.black), (31, THEME.yellow), (16, THEME.red)):
            pygame.draw.polygon(sup, cor, [(int(xe + sk - meia), 0), (int(xe + sk + meia), 0),
                                           (int(xe - sk + meia), h), (int(xe - sk - meia), h)])
        return True

    # ------------------------------------------------------------ primitivas
    def _painel_chanfrado(self, sup: pygame.Surface, rect: pygame.Rect,
                          cor_fundo: tuple[int, ...] = THEME.panel_dark,
                          cor_borda: tuple[int, int, int] = THEME.border_subtle,
                          corte: int = 12, largura_borda: int = 1, *,
                          sombra: bool | None = None) -> None:
        """Painel arcade: paralelogramo inclinado, borda grossa e sombra dura."""
        skew = max(6, min(THEME.skew, int(corte * 1.4), rect.width // 4))
        pts = _poligono_inclinado(rect, skew)
        grande = rect.height >= 44
        if sombra is None:
            sombra = grande
        if sombra:
            off = THEME.shadow_offset if rect.height >= 60 else 4
            pygame.draw.polygon(sup, THEME.black, [(x + off, y + off) for x, y in pts])
        pygame.draw.polygon(sup, cor_fundo[:3], pts)
        bw = (THEME.border_w if largura_borda >= 3 else THEME.border_w_thin if largura_borda >= 2 else 3) if grande else 2
        if largura_borda > 0:
            pygame.draw.polygon(sup, cor_borda, pts, width=bw)

    def _texto(self, sup: pygame.Surface, texto: str, pos: tuple[int, int],
               fonte: str = "normal", cor: tuple[int, int, int] = THEME.text_primary,
               centro: bool = False, sombra: bool = False) -> pygame.Rect:
        f = self._fontes[fonte]
        surf = f.render(texto, True, cor)
        rect = surf.get_rect(center=pos) if centro else surf.get_rect(topleft=pos)
        if sombra:
            off = 3 if fonte in ("hero", "titulo", "placar", "grande") else 2
            s_surf = f.render(texto, True, THEME.shadow)
            sup.blit(s_surf, rect.move(off, off))
        sup.blit(surf, rect)
        return rect

    def _adicionar_botao(self, sup: pygame.Surface, rect: pygame.Rect, texto: str,
                         acao: RequestKind, *, cor: tuple[int, int, int] = THEME.violet,
                         cor_texto: tuple[int, int, int] = THEME.text_primary,
                         cor_borda: tuple[int, int, int] | None = None,
                         payload: int | None = None, pulso: bool = False) -> None:
        hover = rect.collidepoint(self._mouse_pos())
        h = self._hover_amt(f"btn:{texto}:{rect.x}:{rect.y}", hover)
        toque = self._toque_k(rect)
        esc = 1.0 + 0.06 * h - 0.10 * toque
        uso = rect.inflate(int(rect.width * (esc - 1.0)), int(rect.height * (esc - 1.0)))
        cor_uso = lerp_cor(cor, THEME.white, 0.18 * h)
        if toque > 0.0:
            cor_uso = lerp_cor(cor_uso, THEME.yellow, toque)
        pts = _poligono_inclinado(uso, THEME.skew_small + 2)
        off = max(2, int(round(THEME.shadow_offset - 2 - 3 * toque)))
        pygame.draw.polygon(sup, THEME.black, [(x + off, y + off) for x, y in pts])
        pygame.draw.polygon(sup, cor_uso, pts)
        if pulso and not hover:
            borda = lerp_cor(THEME.black, THEME.yellow, 0.5 + 0.5 * math.sin(self._fase_efeito * 2.2))
        else:
            borda = THEME.black
        pygame.draw.polygon(sup, borda, pts, width=4)
        if cor_borda is not None and cor_borda != THEME.black:
            interno = _poligono_inclinado(uso.inflate(-12, -12), THEME.skew_small)
            pygame.draw.polygon(sup, cor_borda, interno, width=2)
        cor_t = THEME.black if toque > 0.5 else cor_texto
        self._texto(sup, texto.upper(), uso.center, "media", cor_t, centro=True,
                    sombra=(cor_t != THEME.text_dark and toque <= 0.5))
        self._botoes.append(_Botao(rect, texto, acao, payload))

    def _desenhar_pill(self, sup: pygame.Surface, texto: str, pos: tuple[int, int],
                       cor_fundo: tuple[int, int, int], cor_texto: tuple[int, int, int],
                       cor_borda: tuple[int, int, int] | None = None,
                       *, centro: bool = False, fonte: str = "pequena") -> pygame.Rect:
        surf = self._fontes[fonte].render(texto, True, cor_texto)
        rect = pygame.Rect(0, 0, surf.get_width() + 28, surf.get_height() + 10)
        if centro:
            rect.center = pos
        else:
            rect.topleft = pos
        pts = _poligono_inclinado(rect, 8)
        pygame.draw.polygon(sup, THEME.black, [(x + 3, y + 3) for x, y in pts])
        pygame.draw.polygon(sup, cor_fundo, pts)
        pygame.draw.polygon(sup, cor_borda or THEME.border_subtle, pts, width=2)
        sup.blit(surf, surf.get_rect(center=rect.center))
        return rect

    def _obter_capa_banner(self, caminho: str | None, largura: int, altura: int) -> pygame.Surface | None:
        if not caminho:
            return None
        chave = (caminho, largura, altura)
        if chave in self._capas_banner_cache:
            return self._capas_banner_cache[chave]
        base = self._obter_capa(caminho, largura, altura)
        if base is None:
            self._capas_banner_cache[chave] = None
            return None
        sup = base.copy()
        fade = pygame.Surface((largura, altura), pygame.SRCALPHA)
        pygame.draw.polygon(fade, (32, 20, 18, 235), [(0, 0), (int(largura * 0.56), 0),
                                                      (int(largura * 0.42), altura), (0, altura)])
        pygame.draw.polygon(fade, (32, 20, 18, 130), [(int(largura * 0.54), 0), (int(largura * 0.72), 0),
                                                      (int(largura * 0.58), altura), (int(largura * 0.40), altura)])
        sup.blit(fade, (0, 0))
        self._capas_banner_cache[chave] = sup
        return sup

    # ---------------------------------------------------- Lobby estilo osu!lazer
    def _desenhar_inicio(self, sup: pygame.Surface, estado: GameState) -> None:
        w, h = sup.get_size()
        agora = self._agora()
        self._fase_efeito += 2.1 * self._dt

        musicas = estado.songs or ((estado.song_title or "Melodia padrão"),)
        sel = min(max(0, estado.selected_song_index), len(musicas) - 1)
        capas = estado.song_covers

        # Troca de música: dispara a transição rápida do painel de detalhes.
        if self._sel_anim != sel:
            if self._sel_anim is not None:
                self._detalhe_t0 = agora
            self._sel_anim = sel
        k_det = ease_out_cubic((agora - self._detalhe_t0) / ANIM.detalhe_s)

        self._desenhar_fundo(sup, animado=False)
        self._desenhar_barra_topo_osu(sup, estado, w)

        top_y = 62
        bot_h = 62
        usable_h = max(320, h - top_y - bot_h - 12)
        esq_rect = pygame.Rect(16, top_y, max(310, int(w * 0.455)), usable_h)
        dir_rect = pygame.Rect(esq_rect.right + 16, top_y, max(280, w - esq_rect.right - 30), usable_h)

        if k_det < 1.0:
            # Painel de detalhes desliza/aparece rapidamente ao trocar de faixa.
            camada = pygame.Surface((w, h), pygame.SRCALPHA)
            self._desenhar_coluna_info_ranking(camada, estado, esq_rect, musicas, sel)
            camada.set_alpha(int(255 * (0.25 + 0.75 * k_det)))
            sup.blit(camada, (-int((1.0 - k_det) * ANIM.detalhe_slide_px), 0))
        else:
            self._desenhar_coluna_info_ranking(sup, estado, esq_rect, musicas, sel)
        self._desenhar_carrossel_osu(sup, estado, dir_rect, musicas, capas, sel)
        self._desenhar_rodape_osu(sup, estado, w, h)

    def _desenhar_barra_topo_osu(self, sup: pygame.Surface, estado: GameState, w: int) -> None:
        alt = 46
        pygame.draw.rect(sup, THEME.black, (0, 0, w, alt))
        pygame.draw.rect(sup, THEME.yellow, (0, alt, w, 3))
        titulo_w = 440
        pygame.draw.polygon(sup, THEME.red, [(0, 0), (titulo_w, 0), (titulo_w - 40, alt), (0, alt)])
        pygame.draw.polygon(sup, THEME.yellow, [(titulo_w, 0), (titulo_w + 30, 0),
                                                (titulo_w - 10, alt), (titulo_w - 40, alt)])
        self._texto(sup, "SELECIONE A MÚSICA", (20, 7), "grande", THEME.white, sombra=True)

        # Status de captura
        fonte_txt = (estado.input_source or "microfone").upper()
        rel_txt = (estado.clock_mode or "auto").upper()
        status_chip = pygame.Rect(titulo_w + 56, 11, 176, 24)
        pts_chip = _poligono_inclinado(status_chip, skew=8)
        pygame.draw.polygon(sup, THEME.dark, pts_chip)
        pygame.draw.polygon(sup, THEME.grey, pts_chip, width=2)
        self._texto(sup, f"{fonte_txt} | {rel_txt}", status_chip.center, "pequena", THEME.yellow, centro=True)

        # Relógio e cartão de perfil / nome do jogador
        relogio_txt = datetime.now().strftime("%H:%M:%S")
        self._texto(sup, relogio_txt, (w - 330, 17), "pequena", THEME.text_muted)

        nome_atual = estado.player_name or "Jogador"
        perfil_rect = pygame.Rect(w - 262, 5, 250, 36)
        hover_p = perfil_rect.collidepoint(self._mouse_pos())
        h_p = self._hover_amt("perfil", hover_p)
        pts_p = _poligono_inclinado(perfil_rect, skew=10)
        pygame.draw.polygon(sup, THEME.yellow if self._editando_nome else lerp_cor(THEME.dark, (70, 46, 56), h_p), pts_p)
        pygame.draw.polygon(sup, THEME.white if self._editando_nome else lerp_cor(THEME.grey, THEME.yellow, h_p),
                            pts_p, width=3)
        cor_txt_p = THEME.black if self._editando_nome else THEME.white

        avatar = pygame.Rect(perfil_rect.left + 14, perfil_rect.top + 6, 24, 24)
        pygame.draw.rect(sup, _cor_faixa(nome_atual), avatar)
        pygame.draw.rect(sup, THEME.black, avatar, width=2)
        inicial = nome_atual.strip()[:1].upper() or "J"
        self._texto(sup, inicial, avatar.center, "normal", THEME.text_dark, centro=True)

        if self._editando_nome:
            caret = "_" if int(self._fase_efeito * 2.5) % 2 == 0 else " "
            exib = _truncar_texto(self._fontes["normal"], self._nome_buffer, perfil_rect.width - 76) + caret
            self._texto(sup, exib, (avatar.right + 8, perfil_rect.top + 3), "normal", cor_txt_p)
            self._texto(sup, "ENTER CONFIRMA", (avatar.right + 8, perfil_rect.top + 20), "pequena", THEME.dark)
        else:
            exib = _truncar_texto(self._fontes["normal"], nome_atual, perfil_rect.width - 128)
            self._texto(sup, exib, (avatar.right + 8, perfil_rect.top + 10), "normal", cor_txt_p)
            self._texto(sup, "[N] EDITAR", (perfil_rect.right - 82, perfil_rect.top + 12), "pequena", THEME.yellow)

        self._botoes_locais.append(_AcaoLocal(perfil_rect, "edit_name"))

    def _desenhar_coluna_info_ranking(self, sup: pygame.Surface, estado: GameState, rect: pygame.Rect,
                                      musicas: tuple[str, ...], sel: int) -> None:
        titulo_atual = estado.song_title or musicas[sel]
        t_m, a_m = _separar_titulo_artista(titulo_atual)

        # Badges superiores estilo osu!lazer (RANKED + Dificuldade + Posicao)
        ranked_r = pygame.Rect(rect.left, rect.top + 2, 74, 22)
        pygame.draw.rect(sup, (255, 214, 10), ranked_r)
        self._texto(sup, "RANKED", ranked_r.center, "pequena", THEME.text_dark, centro=True)

        dif_mapa = {
            "facil": ("FÁCIL", THEME.neon_green),
            "medio": ("MÉDIO", THEME.cyan),
            "dificil": ("DIFÍCIL", THEME.magenta),
        }
        rot_dif, cor_dif = dif_mapa.get(estado.difficulty, ("MÉDIO", THEME.cyan))
        tol_st = estado.good_cents / 100.0
        tol_dif = f"±{tol_st:.2f}".rstrip("0").rstrip(".").replace(".", ",") + " ST"
        dif_r = pygame.Rect(ranked_r.right + 8, rect.top + 2, 82, 22)
        pygame.draw.rect(sup, (52, 34, 32), dif_r)
        pygame.draw.rect(sup, cor_dif, dif_r, width=1)
        self._texto(sup, rot_dif, dif_r.center, "pequena", cor_dif, centro=True)

        self._texto(sup, f"FAIXA {sel + 1}/{len(musicas)}", (dif_r.right + 12, rect.top + 6),
                    "pequena", THEME.text_muted)

        # Título e artista grandes em cabeçalho vermelho arcade
        cab = pygame.Rect(rect.left + 4, rect.top + 28, rect.width - 14, 64)
        self._painel_chanfrado(sup, cab, THEME.red, THEME.black, corte=18, largura_borda=3, sombra=True)
        self._texto(sup, _truncar_texto(self._fontes["titulo"], t_m.upper(), cab.width - 70),
                    (cab.left + 30, cab.top + 6), "titulo", THEME.white, sombra=True)
        self._texto(sup, _truncar_texto(self._fontes["media"], a_m, cab.width - 70),
                    (cab.left + 30, cab.top + 38), "media", THEME.yellow, sombra=True)

        # Linha de metadados + botões de dificuldade
        dur_txt = _formatar_tempo(estado.song_duration_s) if estado.song_duration_s else "MIDI"
        meta_box = pygame.Rect(rect.left, rect.top + 102, rect.width, 46)
        meta_s = pygame.Surface(meta_box.size, pygame.SRCALPHA)
        meta_s.fill((28, 18, 18, 215))
        sup.blit(meta_s, meta_box.topleft)
        pygame.draw.rect(sup, (98, 62, 64), meta_box, width=1)

        self._texto(sup, "DURAÇÃO", (meta_box.left + 12, meta_box.top + 6), "pequena", THEME.text_muted)
        self._texto(sup, dur_txt, (meta_box.left + 12, meta_box.top + 22), "normal", THEME.text_primary)
        self._texto(sup, "TOLERÂNCIA", (meta_box.left + 94, meta_box.top + 6), "pequena", THEME.text_muted)
        self._texto(sup, tol_dif, (meta_box.left + 94, meta_box.top + 22), "normal", cor_dif)

        difs = ((0, "facil", "FÁCIL", THEME.neon_green),
                (1, "medio", "MÉDIO", THEME.cyan),
                (2, "dificil", "DIFÍCIL", THEME.magenta))
        btn_dw = min(88, max(64, (meta_box.width - 208) // 3))
        dx0 = meta_box.right - 3 * (btn_dw + 6) - 4
        for idx_d, ch_d, label_d, cor_d in difs:
            ativo_d = estado.difficulty == ch_d
            dr = pygame.Rect(dx0 + idx_d * (btn_dw + 6), meta_box.top + 7, btn_dw, 32)
            hover_d = dr.collidepoint(self._mouse_pos())
            bg_d = cor_d if ativo_d else ((72, 46, 46) if hover_d else (46, 31, 30))
            fg_d = THEME.text_dark if ativo_d else THEME.text_primary
            bd_d = THEME.text_primary if (ativo_d or hover_d) else (110, 74, 76)
            pygame.draw.rect(sup, bg_d, dr)
            pygame.draw.rect(sup, bd_d, dr, width=1)
            self._texto(sup, label_d, dr.center, "pequena", fg_d, centro=True)
            self._botoes.append(_Botao(dr, label_d, RequestKind.SET_DIFFICULTY, payload=idx_d))

        # Seletor de Tom nominal (todos os 12 tons reais centrados no tom original)
        key_base = estado.song_keys[sel] if sel < len(estado.song_keys) else None
        if key_base is None:
            key_base = (0, False)
        tom_atual_str = _rotulo_tom(key_base, estado.key_shift)
        tom_orig_curto = _rotulo_tom(key_base, 0, curto=True)

        tom_box = pygame.Rect(rect.left, meta_box.bottom + 8, rect.width, 60)
        tom_s = pygame.Surface(tom_box.size, pygame.SRCALPHA)
        tom_s.fill((30, 19, 18, 220))
        sup.blit(tom_s, tom_box.topleft)
        pygame.draw.rect(sup, (98, 62, 64), tom_box, width=1)

        self._texto(sup, "TOM:", (tom_box.left + 10, tom_box.top + 8), "pequena", THEME.text_muted)
        cor_tom = THEME.neon_green if estado.key_shift == 0 else THEME.gold
        self._texto(sup, tom_atual_str, (tom_box.left + 46, tom_box.top + 5), "normal", cor_tom, sombra=True)

        if estado.key_shift == 0:
            self._texto(sup, "ORIGINAL", (tom_box.left + 178, tom_box.top + 8), "pequena", THEME.neon_green)
        else:
            orig_btn = pygame.Rect(tom_box.left + 174, tom_box.top + 4, 134, 20)
            pygame.draw.rect(sup, (62, 40, 36), orig_btn)
            pygame.draw.rect(sup, THEME.cyan, orig_btn, width=1)
            self._texto(sup, f"ORIG: {tom_orig_curto}", orig_btn.center, "pequena", THEME.cyan, centro=True)
            self._botoes.append(_Botao(orig_btn, f"ORIG: {tom_orig_curto}", RequestKind.SET_KEY_SHIFT, payload=0))

        # Botoes de passo rapido (- / +) mostrando exatamente o proximo tom nominal
        step_w = 92
        btn_up = pygame.Rect(tom_box.right - step_w - 6, tom_box.top + 4, step_w, 20)
        btn_dn = pygame.Rect(btn_up.left - step_w - 6, tom_box.top + 4, step_w, 20)
        lbl_dn = f"< {_rotulo_tom(key_base, max(-6, estado.key_shift - 1), curto=True)}"
        lbl_up = f"{_rotulo_tom(key_base, min(6, estado.key_shift + 1), curto=True)} >"
        for b_r, b_lbl, alvo_s, ativo_s in (
            (btn_dn, lbl_dn, estado.key_shift - 1, estado.key_shift > -6),
            (btn_up, lbl_up, estado.key_shift + 1, estado.key_shift < 6),
        ):
            hov_s = ativo_s and b_r.collidepoint(self._mouse_pos())
            pygame.draw.rect(sup, (76, 48, 46) if hov_s else (46, 30, 28), b_r)
            pygame.draw.rect(sup, THEME.cyan if hov_s else ((114, 76, 78) if ativo_s else (62, 44, 44)),
                             b_r, width=1)
            self._texto(sup, b_lbl, b_r.center, "pequena",
                        THEME.text_primary if ativo_s else THEME.text_muted, centro=True)
            if ativo_s:
                self._botoes.append(_Botao(b_r, b_lbl, RequestKind.SET_KEY_SHIFT, payload=alvo_s))

        # Linha com todos os 12 tons musicais nominais clicaveis
        deslocs_12 = tuple(range(-5, 7))
        gap_t = 3
        kw = max(24, (tom_box.width - 16 - gap_t * 11) // 12)
        kx0 = tom_box.left + (tom_box.width - (12 * kw + 11 * gap_t)) // 2
        ky = tom_box.top + 30
        shift_mod = ((estado.key_shift + 5) % 12) - 5
        for idx_k, d_st in enumerate(deslocs_12):
            kr = pygame.Rect(kx0 + idx_k * (kw + gap_t), ky, kw, 24)
            selecionado = (d_st == shift_mod)
            eh_orig = (d_st == 0)
            hov_k = kr.collidepoint(self._mouse_pos())
            if selecionado:
                bg_k = THEME.neon_green if estado.key_shift == 0 else THEME.gold
                fg_k = THEME.text_dark
                bd_k = THEME.text_primary
            else:
                bg_k = (76, 50, 48) if hov_k else ((52, 38, 30) if eh_orig else (40, 27, 26))
                fg_k = THEME.cyan if eh_orig else THEME.text_primary
                bd_k = THEME.cyan if (eh_orig or hov_k) else (92, 60, 62)
            pygame.draw.rect(sup, bg_k, kr)
            pygame.draw.rect(sup, bd_k, kr, width=1)
            k_lbl = _rotulo_tom(key_base, d_st, curto=True)
            self._texto(sup, k_lbl, kr.center, "pequena", fg_k, centro=True)
            self._botoes.append(_Botao(kr, k_lbl, RequestKind.SET_KEY_SHIFT, payload=d_st))

        # Barra compacta de Voz-Guia e Calibracao de Latencia
        cal_box = pygame.Rect(rect.left, tom_box.bottom + 6, rect.width, 32)
        cal_s = pygame.Surface(cal_box.size, pygame.SRCALPHA)
        cal_s.fill((30, 19, 18, 220))
        sup.blit(cal_s, cal_box.topleft)
        pygame.draw.rect(sup, (98, 62, 64), cal_box, width=1)

        guia_r = pygame.Rect(cal_box.left + 8, cal_box.top + 4, 128, 24)
        cor_guia = THEME.neon_green if estado.guide_enabled else (52, 34, 32)
        fg_guia = THEME.text_dark if estado.guide_enabled else THEME.text_muted
        pygame.draw.rect(sup, cor_guia, guia_r)
        pygame.draw.rect(sup, THEME.neon_green if estado.guide_enabled else (108, 72, 74), guia_r, width=1)
        self._texto(sup, "GUIA: ON" if estado.guide_enabled else "GUIA: OFF", guia_r.center, "pequena", fg_guia, centro=True)
        self._botoes.append(_Botao(guia_r, "GUIA", RequestKind.TOGGLE_GUIDE))

        lat_dn = pygame.Rect(guia_r.right + 12, cal_box.top + 4, 40, 24)
        lat_lbl = pygame.Rect(lat_dn.right + 6, cal_box.top + 4, 116, 24)
        lat_up = pygame.Rect(lat_lbl.right + 6, cal_box.top + 4, 40, 24)
        for lr, ltxt, lval in (
            (lat_dn, "-25", max(-200, estado.latency_ms - 25)),
            (lat_up, "+25", min(500, estado.latency_ms + 25)),
        ):
            hov_l = lr.collidepoint(self._mouse_pos())
            pygame.draw.rect(sup, (76, 48, 46) if hov_l else (46, 30, 28), lr)
            pygame.draw.rect(sup, THEME.cyan if hov_l else (108, 72, 74), lr, width=1)
            self._texto(sup, ltxt, lr.center, "pequena", THEME.text_primary, centro=True)
            self._botoes.append(_Botao(lr, ltxt, RequestKind.SET_LATENCY_MS, payload=lval))
        self._texto(sup, f"LAT: {estado.latency_ms:+d} ms", lat_lbl.center, "pequena",
                    THEME.gold if estado.latency_ms != 0 else THEME.text_primary, centro=True)

        cal_x = lat_up.right + 12
        cal_w = max(92, cal_box.right - 8 - cal_x)
        cal_btn = pygame.Rect(cal_x, cal_box.top + 4, cal_w, 24)
        hov_c = cal_btn.collidepoint(self._mouse_pos())
        pygame.draw.rect(sup, (118, 82, 52) if hov_c else (84, 54, 34), cal_btn)
        pygame.draw.rect(sup, THEME.cyan, cal_btn, width=1)
        self._texto(sup, "CALIBRAR", cal_btn.center, "pequena", THEME.text_primary, centro=True)
        self._botoes.append(_Botao(cal_btn, "CALIBRAR", RequestKind.CALIBRATE_LATENCY))

        # Abas de Ranking (RANKING MÚSICA | RANKING GERAL)
        tabs_y = cal_box.bottom + 8
        tab_m_r = pygame.Rect(rect.left, tabs_y, 134, 26)
        tab_g_r = pygame.Rect(tab_m_r.right + 8, tabs_y, 134, 26)
        for tr, ativo_t, rot_t, acao_t in (
            (tab_m_r, not self._ranking_global, "RANKING MÚSICA", "tab_song"),
            (tab_g_r, self._ranking_global, "RANKING GERAL", "tab_global"),
        ):
            cor_tab = (255, 45, 85) if ativo_t else (48, 31, 30)
            pygame.draw.polygon(sup, cor_tab, _poligono_inclinado(tr, skew=8))
            if not ativo_t:
                pygame.draw.polygon(sup, (108, 72, 74), _poligono_inclinado(tr, skew=8), width=1)
            self._texto(sup, rot_t, tr.center, "pequena", THEME.text_primary, centro=True)
            self._botoes_locais.append(_AcaoLocal(tr, acao_t))

        self._texto(sup, "[TAB] ALTERNA ABA", (tab_g_r.right + 12, tabs_y + 6), "pequena", THEME.text_muted)

        # Filtrar ranking para a musica selecionada ou ranking geral
        song_id_sel = estado.song_ids[sel] if sel < len(estado.song_ids) else ""
        if self._ranking_global:
            entradas = list(estado.ranking)
        else:
            entradas = [
                e for e in estado.ranking
                if (song_id_sel and e.song_id == song_id_sel)
                or (not song_id_sel and e.song_title.lower() == titulo_atual.lower())
            ]
        entradas.sort(key=lambda e: (e.score, e.accuracy_pct, e.max_combo), reverse=True)

        pb_h = 48
        list_top = tabs_y + 32
        list_bot = rect.bottom - pb_h - 8
        row_h = 46
        max_rows = max(1, (list_bot - list_top) // row_h)

        if not entradas:
            vazio_r = pygame.Rect(rect.left, list_top + 6, rect.width, min(110, max(64, list_bot - list_top - 12)))
            vx_s = pygame.Surface(vazio_r.size, pygame.SRCALPHA)
            vx_s.fill((30, 19, 18, 210))
            sup.blit(vx_s, vazio_r.topleft)
            pygame.draw.rect(sup, (114, 74, 76), vazio_r, width=1)
            self._texto(sup, "NENHUMA PONTUAÇÃO REGISTRADA AQUI AINDA",
                        (vazio_r.centerx, vazio_r.centery - 10), "normal", THEME.gold, centro=True)
            self._texto(sup, f"Cante como '{estado.player_name}' para inaugurar o #1 do ranking!",
                        (vazio_r.centerx, vazio_r.centery + 12), "pequena", THEME.text_muted, centro=True)
        else:
            for pos_i, entry in enumerate(entradas[:max_rows]):
                r_rect = pygame.Rect(rect.left + pos_i * 3, list_top + pos_i * row_h,
                                     rect.width - pos_i * 3 - 6, row_h - 4)
                destaque_j = entry.player_name.strip().lower() == (estado.player_name or "").strip().lower()
                self._desenhar_card_ranking(sup, r_rect, pos_i + 1, entry, destaque_j, self._ranking_global)

        # Barra fixa inferior: MELHOR PESSOAL
        pb_rect = pygame.Rect(rect.left, rect.bottom - pb_h, rect.width - 4, pb_h)
        nome_cmp = (estado.player_name or "").strip().lower()
        melhor_pos: int | None = None
        melhor_entry: RankingEntry | None = None
        for idx_r, entry in enumerate(entradas):
            if entry.player_name.strip().lower() == nome_cmp:
                melhor_pos = idx_r + 1
                melhor_entry = entry
                break

        self._texto(sup, "MELHOR PESSOAL", (pb_rect.left + 6, pb_rect.top - 14), "pequena", THEME.text_muted)
        if melhor_entry is not None and melhor_pos is not None:
            self._desenhar_card_ranking(sup, pb_rect, melhor_pos, melhor_entry, True, self._ranking_global)
        else:
            pb_s = pygame.Surface(pb_rect.size, pygame.SRCALPHA)
            pb_s.fill((38, 24, 22, 225))
            sup.blit(pb_s, pb_rect.topleft)
            pygame.draw.polygon(sup, (128, 84, 86), _poligono_inclinado(pb_rect, skew=10), width=1)
            self._texto(sup, f"{(estado.player_name or 'JOGADOR').upper()} AINDA SEM RECORDE NESTA ABA",
                        pb_rect.center, "pequena", THEME.text_muted, centro=True)

    def _desenhar_card_ranking(self, sup: pygame.Surface, rect: pygame.Rect, pos: int,
                               entry: RankingEntry, destaque: bool, mostrar_musica: bool) -> None:
        pts = _poligono_inclinado(rect, skew=10)
        bg = (54, 62, 42, 232) if destaque else (44, 30, 28, 224)
        cam = pygame.Surface(rect.size, pygame.SRCALPHA)
        pts_loc = [(x - rect.left, y - rect.top) for x, y in pts]
        pygame.draw.polygon(cam, bg, pts_loc)
        sup.blit(cam, rect.topleft)

        borda = THEME.neon_green if destaque else (THEME.gold if pos == 1 else (102, 72, 70))
        pygame.draw.polygon(sup, borda, pts, width=2 if (destaque or pos == 1) else 1)

        cor_rank = THEME.gold if pos == 1 else (THEME.cyan if pos == 2 else (THEME.amber if pos == 3 else THEME.text_muted))
        rank_r = self._fontes["normal"].render(f"#{pos}", True, cor_rank)
        sup.blit(rank_r, (rect.left + 12, rect.centery - rank_r.get_height() // 2))

        av_r = pygame.Rect(rect.left + 46, rect.top + 6, rect.height - 12, rect.height - 12)
        pygame.draw.rect(sup, _cor_faixa(entry.player_name), av_r)
        self._texto(sup, entry.player_name[:1].upper() or "J", av_r.center, "normal", THEME.text_dark, centro=True)

        meta_w = max(80, rect.width - 285)
        self._texto(sup, _truncar_texto(self._fontes["normal"], entry.player_name, meta_w),
                    (av_r.right + 8, rect.top + 4), "normal",
                    THEME.text_primary if not destaque else THEME.neon_green, sombra=True)

        if mostrar_musica:
            t_s, _ = _separar_titulo_artista(entry.song_title)
            sub_txt = f"{t_s} • {entry.difficulty.upper()}"
        else:
            sub_txt = f"{entry.difficulty.upper()} • {entry.recorded_at}"
        self._texto(sup, _truncar_texto(self._fontes["pequena"], sub_txt, meta_w),
                    (av_r.right + 8, rect.top + 23), "pequena", THEME.text_muted)

        # Grade badge na extremidade direita
        cor_g = _cor_grade(entry.grade)
        grade_r = pygame.Rect(rect.right - 48, rect.top + 6, 36, rect.height - 12)
        pygame.draw.polygon(sup, cor_g, _poligono_inclinado(grade_r, skew=6))
        self._texto(sup, entry.grade, grade_r.center, "normal", THEME.text_dark, centro=True)

        # Score, Accuracy e Combo alinhados a esquerda do grade_r
        score_s = f"{round(entry.score):,}".replace(",", ".")
        self._texto(sup, score_s, (grade_r.left - 76, rect.top + 11), "media", THEME.text_primary, sombra=True)
        self._texto(sup, f"{entry.accuracy_pct:.1f}%", (grade_r.left - 132, rect.top + 18), "pequena", THEME.cyan)
        self._texto(sup, f"x{entry.max_combo}", (grade_r.left - 132, rect.top + 5), "pequena", THEME.text_muted)

    def _desenhar_carrossel_osu(self, sup: pygame.Surface, estado: GameState, rect: pygame.Rect,
                                musicas: tuple[str, ...], capas: tuple[str | None, ...], sel: int) -> None:
        # Caixa de busca
        busca_r = pygame.Rect(rect.left + 10, rect.top, rect.width - 14, 38)
        hover_b = busca_r.collidepoint(self._mouse_pos())
        h_b = self._hover_amt("busca", hover_b)
        pts_b = _poligono_inclinado(busca_r, skew=12)
        pygame.draw.polygon(sup, THEME.black, [(x + 4, y + 4) for x, y in pts_b])
        pygame.draw.polygon(sup, THEME.dark, pts_b)
        bd_b = THEME.yellow if self._editando_busca else lerp_cor(THEME.grey, THEME.white, h_b)
        pygame.draw.polygon(sup, bd_b, pts_b, width=3)

        if self._busca_texto or self._editando_busca:
            caret = "_" if self._editando_busca and int(self._fase_efeito * 2.5) % 2 == 0 else ""
            txt_b = _truncar_texto(self._fontes["normal"], self._busca_texto, busca_r.width - 90) + caret
            cor_b = THEME.text_primary
        else:
            txt_b = "PROCURAR MÚSICA OU ARTISTA... (TECLE /)"
            cor_b = THEME.text_muted
        self._texto(sup, txt_b, (busca_r.left + 24, busca_r.top + 10), "normal", cor_b)

        if self._busca_texto:
            limp_r = pygame.Rect(busca_r.right - 40, busca_r.top + 6, 26, 26)
            pygame.draw.rect(sup, THEME.red, limp_r)
            pygame.draw.rect(sup, THEME.black, limp_r, width=3)
            self._texto(sup, "X", limp_r.center, "pequena", THEME.white, centro=True)
            self._botoes_locais.append(_AcaoLocal(limp_r, "clear_search"))
        self._botoes_locais.append(_AcaoLocal(busca_r, "edit_search"))

        # Faixa de cores arcade
        grad_r = pygame.Rect(rect.left + 10, busca_r.bottom + 10, rect.width - 14, 14)
        cores_arco = (THEME.yellow, THEME.orange, THEME.red, THEME.pink, THEME.white, THEME.grey)
        seg_w = grad_r.width // len(cores_arco)
        for ci, c_seg in enumerate(cores_arco):
            sx = grad_r.left + ci * seg_w
            sw = (grad_r.right - sx) if ci == len(cores_arco) - 1 else seg_w
            pygame.draw.polygon(sup, c_seg, _poligono_inclinado(pygame.Rect(sx, grad_r.top, sw + 8, grad_r.height), 8))
        pygame.draw.rect(sup, THEME.black, grad_r, width=2)

        q = self._busca_texto.strip().lower()
        filtrados = [i for i, nome in enumerate(musicas) if not q or q in nome.lower()]
        count_txt = f"{len(filtrados)} DE {len(musicas)} MÚSICAS" if q else f"{len(musicas)} MÚSICAS NO CATÁLOGO"
        info_y = grad_r.bottom + 8
        self._texto(sup, count_txt, (rect.left + 12, info_y), "pequena", THEME.yellow)
        self._texto(sup, "W/S MÚSICA  |  A/D DIFICULDADE  |  ESPAÇO CANTAR",
                    (rect.right - 332, info_y), "pequena", THEME.text_muted)

        lista_top = info_y + 24
        lista_h = max(120, rect.bottom - lista_top - 4)
        if not filtrados:
            vazio = pygame.Rect(rect.left + 20, lista_top + 24, rect.width - 36, 90)
            self._painel_chanfrado(sup, vazio, THEME.dark, THEME.red, corte=14, largura_borda=3)
            self._texto(sup, "NENHUMA MÚSICA ENCONTRADA PARA A BUSCA", vazio.center, "normal", THEME.coral, centro=True)
            return

        # Posição do destaque e do scroll: suavização exponencial baseada em dt.
        row_h = min(80, max(62, lista_h // 6))
        visiveis = max(1, lista_h // row_h)
        pos_sel = filtrados.index(sel) if sel in filtrados else 0
        alvo_scroll = float(max(0, min(pos_sel - (visiveis - 1) / 2.0, len(filtrados) - visiveis)))
        if self._pos_destaque is None or self._pos_scroll is None:
            self._pos_destaque, self._pos_scroll = float(pos_sel), alvo_scroll
        else:
            self._pos_destaque = aproximar(self._pos_destaque, float(pos_sel), ANIM.taxa_destaque, self._dt)
            self._pos_scroll = aproximar(self._pos_scroll, alvo_scroll, ANIM.taxa_scroll, self._dt)
            if abs(self._pos_destaque - pos_sel) < 0.002:
                self._pos_destaque = float(pos_sel)
            if abs(self._pos_scroll - alvo_scroll) < 0.002:
                self._pos_scroll = alvo_scroll
        pos_d, pos_s = self._pos_destaque, self._pos_scroll

        area_lista = pygame.Rect(rect.left - 4, lista_top, rect.width + 8, lista_h)
        sup.set_clip(area_lista)
        mouse = self._mouse_pos()
        f_ini = max(0, int(math.floor(pos_s)) - 1)
        f_fim = min(len(filtrados), int(math.ceil(pos_s + visiveis)) + 2)
        # Cartões inativos primeiro; o destaque é desenhado por cima (sombra dura).
        ordem = sorted(range(f_ini, f_fim), key=lambda f: -abs(f - pos_d))
        for f_idx in ordem:
            k = filtrados[f_idx]
            peso = ease_out_cubic(max(0.0, 1.0 - abs(f_idx - pos_d)))
            y_slot = lista_top + (f_idx - pos_s) * row_h
            alt_ativo = row_h - 4
            alt_inativo = row_h - 16
            alt = int(round(lerp(alt_inativo, alt_ativo, peso)))
            topo = int(round(y_slot + (row_h - 4 - alt) / 2.0))
            desloc = int(round(lerp(30, 0, peso)))
            card = pygame.Rect(rect.left + 26 + desloc, topo, rect.width - 26 - desloc - 12, alt)
            hover = card.collidepoint(mouse) and area_lista.collidepoint(mouse)
            h_c = self._hover_amt(f"song:{k}", hover)
            pts_card = _poligono_inclinado(card, skew=THEME.skew)
            cor_capa = _cor_faixa(musicas[k])

            if peso > 0.05:
                off = max(2, int(round(THEME.shadow_offset * peso)))
                pygame.draw.polygon(sup, THEME.black, [(x + off, y + off) for x, y in pts_card])
            cor_fundo = lerp_cor(lerp_cor(THEME.dark, (62, 42, 50), h_c), THEME.yellow, peso)
            cor_borda = lerp_cor(lerp_cor(THEME.grey, THEME.pink, h_c), THEME.black, peso)
            pygame.draw.polygon(sup, cor_fundo, pts_card)
            pygame.draw.polygon(sup, cor_borda, pts_card, width=int(round(lerp(THEME.border_w_thin, THEME.border_w, peso))))

            # Seta vermelha do item selecionado (entra junto com o destaque).
            if peso > 0.15:
                s = 15 * peso
                cy = card.centery
                tri = [(rect.left + 2, cy - 2.1 * s), (rect.left + 2 + 2.0 * s, cy), (rect.left + 2, cy + 2.1 * s)]
                pygame.draw.polygon(sup, THEME.red, tri)
                pygame.draw.polygon(sup, THEME.black, tri, width=3)

            cor_num = lerp_cor(THEME.pink, THEME.red, peso)
            cor_tit = lerp_cor(THEME.white, THEME.black, peso)
            cor_art = lerp_cor(THEME.grey, THEME.dark, peso)
            self._texto(sup, f"{filtrados.index(k) + 1:02d}", (card.left + 34, card.centery), "item", cor_num, centro=True)

            caminho_capa = capas[k] if k < len(capas) else None
            lado = card.height - 16
            thumb = pygame.Rect(card.left + 62, card.top + 8, lado, lado)
            img = self._obter_capa(caminho_capa, thumb.width, thumb.height)
            if img is not None:
                sup.blit(img, thumb.topleft)
            else:
                pygame.draw.rect(sup, cor_capa, thumb)
            pygame.draw.rect(sup, THEME.black, thumb, width=3)

            titulo_m, artista_m = _separar_titulo_artista(musicas[k])
            txt_x = thumb.right + 14
            max_tw = max(60, card.right - 130 - txt_x)
            self._texto(sup, _truncar_texto(self._fontes["item"], titulo_m, max_tw),
                        (txt_x, card.top + max(4, (card.height - 38) // 2)), "item", cor_tit)
            self._texto(sup, _truncar_texto(self._fontes["normal"], artista_m, max_tw),
                        (txt_x, card.top + max(4, (card.height - 38) // 2) + 24), "normal", cor_art)

            # Barras de dificuldade estilo arcade.
            dific = 2 + (sum(ord(c) for c in musicas[k]) % 4)
            for b in range(5):
                br = pygame.Rect(card.right - 108 + b * 20, card.centery - 11, 14, 22)
                cor_b = (lerp_cor(THEME.orange, THEME.red, peso) if b < dific
                         else lerp_cor(THEME.grey_dim, THEME.black, peso))
                pygame.draw.rect(sup, cor_b, br)
                if peso > 0.5:
                    pygame.draw.rect(sup, THEME.black, br, width=2)

            if area_lista.colliderect(card):
                self._botoes.append(_Botao(card, musicas[k], RequestKind.SELECT_SONG, payload=k))
        sup.set_clip(None)

    def _desenhar_rodape_osu(self, sup: pygame.Surface, estado: GameState, w: int, h: int) -> None:
        rod_h = 62
        agora = self._agora()
        pygame.draw.rect(sup, THEME.black, (0, h - rod_h, w, rod_h))
        pygame.draw.rect(sup, THEME.yellow, (0, h - rod_h, w, 3))

        mouse = self._mouse_pos()

        # SAIR (vermelho) + botões utilitários inclinados
        def botao_inclinado(r: pygame.Rect, rot: str, cor: tuple[int, int, int], chave: str,
                            fonte: str = "pequena") -> pygame.Rect:
            h_u = self._hover_amt(chave, r.collidepoint(mouse))
            toque = self._toque_k(r)
            esc = 1.0 + 0.06 * h_u - 0.10 * toque
            uso = r.inflate(int(r.width * (esc - 1.0)), int(r.height * (esc - 1.0)))
            pts = _poligono_inclinado(uso, skew=12)
            pygame.draw.polygon(sup, THEME.black, [(x + 3, y + 3) for x, y in pts])
            cor_u = lerp_cor(lerp_cor(cor, THEME.white, 0.18 * h_u), THEME.yellow, toque)
            pygame.draw.polygon(sup, cor_u, pts)
            pygame.draw.polygon(sup, THEME.white if h_u > 0.5 else THEME.grey, pts, width=2)
            self._texto(sup, rot, uso.center, fonte, THEME.black if toque > 0.5 else THEME.white, centro=True)
            return r

        sair_r = pygame.Rect(14, h - rod_h + 10, 130, rod_h - 20)
        botao_inclinado(sair_r, "SAIR", THEME.red, "sair", "media")
        self._botoes.append(_Botao(sair_r, "SAIR", RequestKind.CLOSE))

        utils = (
            ("NOME [N]", "edit_name", THEME.dark),
            ("ALEATÓRIA", "random_song", THEME.dark),
            ("ABA [TAB]", "tab_song" if self._ranking_global else "tab_global", THEME.dark),
        )
        ux = sair_r.right + 14
        for u_rot, u_acao, u_cor in utils:
            ur = pygame.Rect(ux, h - rod_h + 14, 112, rod_h - 28)
            botao_inclinado(ur, u_rot, u_cor, f"util:{u_acao}")
            self._botoes_locais.append(_AcaoLocal(ur, u_acao))
            ux = ur.right + 12

        # Botão JOGAR (vermelho, grande, inclinado) + tecla ENTER
        play_rect = pygame.Rect(w - 332, h - rod_h - 8, 316, rod_h + 2)
        self._rect_jogar = play_rect
        hover_p = play_rect.collidepoint(mouse)
        h_p = self._hover_amt("jogar", hover_p)
        toque = self._toque_k(play_rect)
        k_conf = (agora - self._confirmar_t0) / ANIM.confirmar_s
        pop = (1.0 - ease_out_cubic(k_conf)) if 0.0 <= k_conf < 1.0 else 0.0
        pulso = 0.5 + 0.5 * math.sin(self._fase_efeito * 2.4)
        esc = 1.0 + 0.04 * h_p + 0.07 * pop - 0.08 * toque + 0.015 * pulso
        uso = play_rect.inflate(int(play_rect.width * (esc - 1.0)), int(play_rect.height * (esc - 1.0)))
        pts = _poligono_inclinado(uso, skew=26)
        pygame.draw.polygon(sup, THEME.black, [(x + 7, y + 7) for x, y in pts])
        cor_play = lerp_cor(lerp_cor(THEME.red, THEME.pink, 0.45 * h_p), THEME.yellow, max(toque, pop * 0.7))
        pygame.draw.polygon(sup, cor_play, pts)
        pygame.draw.polygon(sup, THEME.black, pts, width=6)
        cor_txt_play = THEME.black if max(toque, pop) > 0.5 else THEME.white
        self._texto(sup, "JOGAR", (uso.left + 108, uso.centery), "titulo", cor_txt_play, centro=True,
                    sombra=cor_txt_play == THEME.white)
        tecla = pygame.Rect(0, 0, 100, 34)
        tecla.center = (uso.right - 82, uso.centery)
        pygame.draw.rect(sup, THEME.yellow, tecla)
        pygame.draw.rect(sup, THEME.black, tecla, width=4)
        self._texto(sup, "ENTER", tecla.center, "normal", THEME.black, centro=True)
        self._botoes.append(_Botao(play_rect, "JOGAR", RequestKind.START))

        # Aviso central ou status de calibração / erro de validação
        msg_av = "USE FONES DE OUVIDO PARA EVITAR VAZAMENTO NO MICROFONE"
        cor_av = THEME.text_muted
        if estado.last_request and not estado.last_request.accepted and estado.last_request.reason:
            msg_av = estado.last_request.reason.message
            cor_av = THEME.coral
        elif estado.calibration_status:
            msg_av = estado.calibration_status
            cor_av = THEME.yellow
        elif estado.guide_enabled:
            msg_av = "VOZ-GUIA ATIVA: USE FONES PARA NÃO CAPTAR O GUIA NO MICROFONE"
            cor_av = THEME.gold
        max_cw = max(120, play_rect.left - 30 - ux)
        self._texto(sup, _truncar_texto(self._fontes["pequena"], msg_av, max_cw),
                    (ux + max_cw // 2, h - rod_h // 2 + 2), "pequena", cor_av, centro=True)


    # ---------------------------------------------------- Tempo & Faixa Estáveis
    def _tempo_visual_estavel(self, estado: GameState) -> float:
        """Relógio visual estritamente monotônico por sessão (nunca treme/retrocede)."""
        if estado.session_id is not None and estado.session_id != self._sessao_visual:
            self._sessao_visual = estado.session_id
            self._t_visual = None
            self._faixa_fixa = None
            self._oitava_sessao = None

        if estado.song_time_s is not None:
            dt_pub = 0.0
            if estado.phase is Phase.RUNNING and estado.published_monotonic_s is not None:
                dt_pub = min(0.04, max(0.0, time.perf_counter() - estado.published_monotonic_s))
            t_alvo = estado.song_time_s + dt_pub
        elif estado.count_in_remaining_s is not None:
            t_alvo = -estado.count_in_remaining_s
        else:
            t_alvo = 0.0

        if estado.session_id is None:
            return t_alvo
        if self._t_visual is None:
            self._t_visual = t_alvo
        else:
            # Garante monotonicidade estrita durante COUNT_IN -> RUNNING -> DRAINING.
            self._t_visual = max(self._t_visual, t_alvo)
        return self._t_visual

    def _faixa_midi_fixa(self, estado: GameState) -> tuple[int, int]:
        """Faixa vertical fixa alinhada às notas da música (±7 semitons).

        Como a afinação é avaliada por equivalência de oitava e o cursor visual
        projeta a voz para a oitava da melodia, toda nota cantada (em qualquer
        oitava confortável) permanece confortavelmente dentro da pista sem
        jamais prender na borda nem tremer a tela.
        """
        if not estado.reference_notes:
            return self.midi_min, self.midi_max
        assinatura = (len(estado.reference_notes), estado.reference_notes[0].midi_note,
                      estado.reference_notes[-1].midi_note)
        if self._faixa_fixa is not None and self._faixa_fixa[0] == assinatura:
            return self._faixa_fixa[1]
        midis = [n.midi_note for n in estado.reference_notes]
        lo = min(midis) - 7
        hi = max(midis) + 7
        while hi - lo < 22:
            lo -= 1
            hi += 1
        self._faixa_fixa = (assinatura, (lo, hi))
        return lo, hi

    @staticmethod
    def _alinhar_oitava_visual(m_vis: float, referencia_midi: float) -> float:
        """Projeta `m_vis` para a oitava mais próxima da referência (±6 semitons)."""
        return referencia_midi + ((m_vis - referencia_midi + 6.0) % 12.0 - 6.0)

    def _oitava_visual_consistente(self, estado: GameState, midi_centro: float,
                                   t_agora: float | None = None) -> float:
        """Calcula deslocamento inteiro de oitavas (`12 * k`) alinhado às notas-alvo atuais.

        Pareia a voz cantada com a nota de referência em cada instante (`ref_ts`) na
        janela recente (~1,5 s), evitando travar na oitava errada quando o centro
        global da música difere do verso (ex.: Evidências) ou por poucas amostras iniciais.
        """
        pontos: list[tuple[float, float]] = []
        for ts, f0 in estado.pitch_history:
            if f0 is not None:
                pontos.append((ts, _hz_para_midi_visual(f0, self.tuning_a4_hz)))
        if estado.display_f0_hz is not None:
            t_ref = t_agora if t_agora is not None else (
                estado.song_time_s if estado.song_time_s is not None else (pontos[-1][0] if pontos else 0.0)
            )
            pontos.append((t_ref, _hz_para_midi_visual(estado.display_f0_hz, self.tuning_a4_hz)))
        if not pontos:
            return self._oitava_sessao or 0.0

        t_lim = pontos[-1][0] - 1.5
        recentes = [(ts, m) for ts, m in pontos if ts >= t_lim]
        uso = recentes if len(recentes) >= 12 else pontos

        # Usa pareamento direto com a barra alvo em cada timestamp sempre que possível.
        diffs_pareados: list[float] = []
        for ts, m in uso:
            ref = self._nota_referencia_em(estado, ts)
            if ref is None and ts == pontos[-1][0] and estado.expected_midi_note is not None:
                ref = estado.expected_midi_note
            if ref is not None:
                diffs_pareados.append(float(ref) - m)

        if len(diffs_pareados) < 6 and len(uso) < len(pontos):
            # Se a janela recente só tem silêncio/pausa de notas, tenta toda a história.
            diffs_pareados = []
            for ts, m in pontos:
                ref = self._nota_referencia_em(estado, ts)
                if ref is not None:
                    diffs_pareados.append(float(ref) - m)

        diffs = diffs_pareados if diffs_pareados else [midi_centro - m for _, m in uso]
        diffs.sort()
        med_diff = diffs[len(diffs) // 2]

        if self._oitava_sessao is not None:
            # Só troca de oitava quando houver evidência sólida (>=18 quadros pareados) além de 7,5 st.
            if len(diffs_pareados) < 18 or abs(med_diff - self._oitava_sessao) <= 7.5:
                return self._oitava_sessao

        desloc = 12.0 * round(med_diff / 12.0)
        if len(diffs_pareados) >= 18:
            self._oitava_sessao = desloc
        return desloc

    def _ajustar_oitava_se_afinado(self, m_vis: float, ref: int | None) -> float:
        """Encaixa na oitava da barra apenas quando a voz está realmente afinada nela."""
        if ref is None or abs(m_vis - ref) < 8.5:
            return m_vis
        proj = self._alinhar_oitava_visual(m_vis, float(ref))
        return proj if abs(proj - ref) <= 2.5 else m_vis

    @staticmethod
    def _suavizar_spikes_visuais(midis: list[float], raio: int = 4) -> list[float]:
        """Dobra harmônicos/sub-harmônicos transitórios (±12, ±19, ±24 st) e aplica mediana."""
        n = len(midis)
        if n == 2:
            if midis[1] - midis[0] < -5.0:
                for h_shift in (-12.0, -19.01955, -24.0):
                    cand = midis[1] - h_shift
                    if abs(cand - midis[0]) <= 3.5:
                        return [midis[0], cand]
            return list(midis)
        if n < 3:
            return list(midis)
        # Base do segmento usando 35o percentil (harmônicos espúrios saltam para cima),
        # protegendo contra cauda sub-harmônica grave em segmentos curtos.
        ord_m = sorted(midis)
        base = ord_m[max(0, int(0.35 * (n - 1)))]
        med = ord_m[n // 2]
        if med - base >= 9.0 and abs(midis[0] - med) <= 3.5:
            base = med
        dobrados: list[float] = []
        ref = base
        for m in midis:
            melhor = m
            if abs(m - ref) > 5.0:
                for h_shift in (12.0, 19.01955, 24.0, -12.0, -19.01955, -24.0):
                    cand = m - h_shift
                    if abs(cand - ref) <= 3.5 and abs(cand - ref) < abs(melhor - ref):
                        melhor = cand
            dobrados.append(melhor)
            if abs(melhor - ref) <= 5.0:
                ref = 0.7 * ref + 0.3 * melhor

        filtrados: list[float] = []
        for i in range(n):
            jan = sorted(dobrados[max(0, i - raio):min(n, i + raio + 1)])
            filtrados.append(jan[len(jan) // 2])
        return filtrados

    @staticmethod
    def _cortar_spike_final_segmento(
        pts: list[tuple[float, float]],
        *,
        encerrado: bool,
        janela_max: int = 12,
    ) -> list[tuple[float, float]]:
        """Remove o spike descendente de relaxamento glótico ao parar de falar/cantar.

        Quando a voz cessa, a pressão subglótica cai antes do gate de energia (-45 dBFS),
        gerando uma queda rápida de altura nos quadros finais sem formar novo platô estável.
        - Em segmentos já encerrados (`encerrado=True`), poda a cauda descendente instável.
        - No segmento ativo (`encerrado=False`), segura o último nível estável até que a
          voz cesse ou sustente de fato uma nova nota grave (>= 5 quadros planos).
        """
        n = len(pts)
        if n < 2:
            return pts
        ms = [m for _, m in pts]
        if n == 2:
            if ms[0] - ms[1] >= 0.55:
                return [pts[0]] if encerrado else [pts[0], (pts[1][0], ms[0])]
            return pts

        w_ini = max(0, n - janela_max)
        plat_j: int | None = None
        for j in range(n - 1, max(3, w_ini + 3), -1):
            bloco5 = ms[j - 4:j + 1]
            if max(bloco5) - min(bloco5) <= 0.42 and bloco5[-1] - bloco5[0] >= -0.22:
                plat_j = j
                break
        if plat_j == n - 1:
            return pts

        if plat_j is not None:
            anc_idx = plat_j
        else:
            topo = max(ms[w_ini:n - 1])
            anc_idx = w_ini
            for k in range(n - 2, w_ini - 1, -1):
                if topo - ms[k] <= 0.30:
                    anc_idx = k
                    break

        anc_val = ms[anc_idx]
        if anc_val - ms[-1] < 0.50 and anc_val - min(ms[anc_idx + 1:]) < 0.60:
            return pts

        corte = anc_idx + 1
        if encerrado:
            if corte >= 2:
                return pts[:corte]
            return [(ts, max(m, anc_val)) for ts, m in pts]
        return pts[:corte] + [(ts, max(m, anc_val)) for ts, m in pts[corte:]]

    @staticmethod
    def _midi_centro_musica(estado: GameState) -> float:
        if not estado.reference_notes:
            return 60.0
        ordenados = sorted(n.midi_note for n in estado.reference_notes)
        return float(ordenados[len(ordenados) // 2])

    @staticmethod
    def _nota_referencia_em(estado: GameState, t: float) -> int | None:
        notas = estado.reference_notes
        if not notas:
            return None
        lo, hi = 0, len(notas) - 1
        while lo <= hi:
            meio = (lo + hi) // 2
            n = notas[meio]
            if t < n.start_s:
                hi = meio - 1
            elif t >= n.end_s:
                lo = meio + 1
            else:
                return n.midi_note
        return None

    def _calcular_layout_pista(self, area: pygame.Rect, estado: GameState) -> tuple[pygame.Rect, int, int, int]:
        """Devolve `(plot, midi_lo, midi_hi, span_midi)` compartilhado por barras e cursor."""
        midi_lo, midi_hi = self._faixa_midi_fixa(estado)
        span_midi = max(1, midi_hi - midi_lo + 1)
        margem_esq = 56
        plot = pygame.Rect(area.left + margem_esq, area.top + 10,
                           area.width - margem_esq - 12, area.height - 20)
        return plot, midi_lo, midi_hi, span_midi

    @staticmethod
    def _midi_para_y(midi_val: float, plot: pygame.Rect, midi_lo: int, span_midi: int) -> float:
        """Converte MIDI contínuo (ou centro midi + 0.5) para Y com eixo invertido."""
        frac = (midi_val - midi_lo) / span_midi
        return plot.bottom - frac * plot.height

    # -------------------------------------------------------------- Gameplay
    def _desenhar_partida(self, sup: pygame.Surface, estado: GameState) -> None:
        w, h = sup.get_size()
        agora = self._agora()
        t_agora = self._tempo_visual_estavel(estado)

        # Gatilhos visuais de "pop" (somente animação): feedback de nota e combo.
        chave_fb = (estado.feedback_note_index, estado.feedback) if estado.feedback is not None else None
        if chave_fb != self._fb_chave:
            self._fb_chave = chave_fb
            if chave_fb is not None:
                self._fb_t0 = agora
        if estado.combo != self._combo_ant:
            if estado.combo > self._combo_ant:
                self._combo_t0 = agora
            self._combo_ant = estado.combo

        # ---------------- HUD superior arcade: PONTOS | TÍTULO + PROGRESSO | MULTIPLICADOR
        hud_top, hud_h = 12, 86
        w_pts = min(316, max(220, int(w * 0.255)))
        w_mul = min(304, max(210, int(w * 0.245)))
        pontos = pygame.Rect(16, hud_top, w_pts, hud_h)
        mult_r = pygame.Rect(w - 16 - w_mul, hud_top, w_mul, hud_h)
        self._painel_chanfrado(sup, pontos, THEME.yellow, THEME.black, corte=18, largura_borda=3)
        self._painel_chanfrado(sup, mult_r, THEME.red, THEME.black, corte=18, largura_borda=3)

        score_val = estado.score or 0.0
        score_txt = "--" if estado.score is None else f"{round(estado.score):,}".replace(",", ".")
        acc_txt = "--" if estado.accuracy_pct is None else f"{estado.accuracy_pct:.1f}%"
        self._texto(sup, "PONTOS", (pontos.left + 32, pontos.top + 8), "pequena", THEME.dark)
        acc_lbl = f"PRECISÃO {acc_txt}"
        w_acc = self._fontes["pequena"].size(acc_lbl)[0]
        self._texto(sup, acc_lbl, (pontos.right - 22 - w_acc, pontos.top + 8), "pequena", THEME.dark)
        self._texto(sup, score_txt, (pontos.left + 32, pontos.top + 22), "placar", THEME.black)
        estrelas_cheias = 0 if estado.score is None else min(5, int(score_val / 180.0))
        for s_i in range(5):
            c_est = THEME.red if s_i < estrelas_cheias else (206, 168, 22)
            ptsx = _pontos_estrela(pontos.left + 40 + s_i * 22, pontos.bottom - 13, 8.5, 3.8)
            pygame.draw.polygon(sup, c_est, ptsx)
            pygame.draw.polygon(sup, THEME.black, ptsx, width=2)

        mult = 4 if estado.combo >= 20 else 3 if estado.combo >= 10 else 2 if estado.combo >= 5 else 1
        self._texto(sup, "MULTIPLICADOR", (mult_r.left + 32, mult_r.top + 8), "pequena", THEME.white)
        max_lbl = f"MÁX {estado.max_combo}"
        w_max = self._fontes["pequena"].size(max_lbl)[0]
        self._texto(sup, max_lbl, (mult_r.right - 22 - w_max, mult_r.top + 8), "pequena", THEME.yellow)
        self._texto(sup, f"x{mult}", (mult_r.left + 34, mult_r.top + 24), "hero", THEME.yellow, sombra=True)
        sq_x0 = mult_r.right - 134
        for k_q in range(4):
            qr = pygame.Rect(sq_x0 + k_q * 26, mult_r.top + 44, 20, 20)
            pygame.draw.rect(sup, THEME.yellow if k_q < mult else THEME.black, qr)
            pygame.draw.rect(sup, THEME.black, qr, width=3)

        # Centro: título com sombra vermelha + artista/pills + barra de progresso inclinada
        c_esq, c_dir = pontos.right + 18, mult_r.left - 18
        c_larg = max(140, c_dir - c_esq)
        c_meio = (c_esq + c_dir) // 2
        titulo_bruto = (estado.song_title or estado.song_id or "SESSÃO")
        t_m, a_m = _separar_titulo_artista(titulo_bruto)
        tit_surf = self._fontes["titulo"].render(_truncar_texto(self._fontes["titulo"], t_m.upper(), c_larg), True, THEME.white)
        tit_shad = self._fontes["titulo"].render(_truncar_texto(self._fontes["titulo"], t_m.upper(), c_larg), True, THEME.red)
        tit_r = tit_surf.get_rect(midtop=(c_meio, hud_top + 2))
        sup.blit(tit_shad, tit_r.move(3, 3))
        sup.blit(tit_surf, tit_r)

        dur = estado.song_duration_s or 0.0
        dif_lbl, cor_dif = {
            "facil": ("FÁCIL", THEME.yellow),
            "medio": ("MÉDIO", THEME.orange),
            "dificil": ("DIFÍCIL", THEME.red),
        }.get(estado.difficulty, ("MÉDIO", THEME.orange))
        sel = min(max(0, estado.selected_song_index), max(0, len(estado.song_keys) - 1))
        key_base = estado.song_keys[sel] if sel < len(estado.song_keys) else None
        sub_partes = [a_m] if a_m != "Catálogo" else []
        sub_partes.append(dif_lbl)
        if key_base is not None:
            sub_partes.append(f"TOM {_rotulo_tom(key_base, estado.key_shift, curto=True)}")
        if estado.phase is Phase.PREPARING:
            sub_partes.append("PREPARANDO...")
        elif estado.phase is Phase.COUNT_IN:
            sub_partes.append(f"PREPARE-SE {estado.count_in_remaining_s or 0.0:.1f}s")
        elif estado.phase is Phase.DRAINING:
            sub_partes.append("FINALIZANDO")
        sub_txt = _truncar_texto(self._fontes["pequena"], "  •  ".join(sub_partes), c_larg)
        self._texto(sup, sub_txt, (c_meio, hud_top + 46), "pequena", THEME.grey, centro=True)

        # Barra de progresso arcade inclinada + tempo à direita
        tempo_txt = f"{_formatar_tempo(max(0.0, t_agora))} / {_formatar_tempo(dur)}" if dur > 0 else "--:--"
        tw_tempo = self._fontes["pequena"].size(tempo_txt)[0] + 10
        prog_w = max(80, c_larg - tw_tempo - 8)
        prog_rect = pygame.Rect(c_esq + 4, hud_top + 64, prog_w, 18)
        pygame.draw.rect(sup, THEME.black, prog_rect)
        inner = prog_rect.inflate(-6, -6)
        pygame.draw.rect(sup, THEME.dark, inner)
        if dur > 0:
            frac = max(0.0, min(1.0, max(0.0, t_agora) / dur))
            larg_prog = int(inner.width * frac)
            if larg_prog > 0:
                rx = min(inner.right, inner.left + larg_prog)
                pygame.draw.polygon(sup, THEME.red, [
                    (inner.left, inner.top),
                    (min(inner.right, rx + 6), inner.top),
                    (max(inner.left, rx - 4), inner.bottom),
                    (inner.left, inner.bottom),
                ])
        self._texto(sup, tempo_txt, (prog_rect.right + 8, prog_rect.top + 3), "pequena", THEME.white)

        # ---------------- Pista de Pitch (largura total com bordas amarelas grossas)
        topo_pista = hud_top + hud_h + 12
        tuner_h = 44
        bottom_h = max(130, min(176, int(h * 0.235)))
        lane_h = max(170, h - topo_pista - tuner_h - bottom_h - 32)
        area_roll = pygame.Rect(0, topo_pista, w, lane_h)
        self._desenhar_piano_roll(sup, area_roll, estado, t_agora)
        self._desenhar_feedback_pop(sup, estado, area_roll, agora)

        # ---------------- Faixa compacta de afinador + botão CANCELAR
        tuner_rect = pygame.Rect(16, area_roll.bottom + 8, w - 32, tuner_h)
        self._desenhar_rodape(sup, tuner_rect, estado)

        # ---------------- Linha inferior arcade: COMBO (vermelho) + LETRAS (branco)
        bot_y = tuner_rect.bottom + 8
        bot_h = max(116, h - bot_y - 12)
        combo_w = min(320, max(210, int(w * 0.26)))
        combo_rect = pygame.Rect(20, bot_y, combo_w, bot_h)
        self._desenhar_painel_combo(sup, combo_rect, estado, agora)

        letra_x = combo_rect.right + 34
        letra_rect = pygame.Rect(letra_x, bot_y, max(240, w - letra_x - 20), bot_h)
        self._desenhar_letras(sup, letra_rect, estado, t_agora)

    def _desenhar_painel_combo(self, sup: pygame.Surface, rect: pygame.Rect,
                               estado: GameState, agora: float) -> None:
        self._painel_chanfrado(sup, rect, THEME.red, THEME.black, corte=20, largura_borda=3)
        self._texto(sup, "COMBO", (rect.centerx, rect.top + 18), "titulo", THEME.yellow, centro=True, sombra=True)

        k_c = (agora - self._combo_t0) / ANIM.combo_pop_s
        fonte_num = self._fontes["combo_num"] if rect.height >= 140 else self._fontes["hero"]
        num = fonte_num.render(str(estado.combo), True, THEME.white)
        sombra_num = fonte_num.render(str(estado.combo), True, THEME.black)
        base = pygame.Surface((num.get_width() + 6, num.get_height() + 6), pygame.SRCALPHA)
        base.blit(sombra_num, (4, 4))
        base.blit(num, (0, 0))
        if self._dt > 0.0 and 0.0 <= k_c < 1.0:
            esc = lerp(1.45, 1.0, ease_out_back(k_c))
            base = pygame.transform.smoothscale(base, (max(1, int(base.get_width() * esc)),
                                                       max(1, int(base.get_height() * esc))))
        alvo_y = rect.top + 42 + (rect.height - 46) // 2
        sup.blit(base, base.get_rect(center=(rect.centerx, alvo_y)))

        # Estrelas/fagulhas arcade ao lado do painel quando o combo está ativo.
        if estado.combo >= 3:
            pulso = 0.85 + 0.15 * math.sin(self._fase_efeito * 4.5)
            sparks = (
                (rect.right + 8, rect.top + 22, THEME.yellow, 11 * pulso),
                (rect.right + 22, rect.top + 58, THEME.pink, 9 * pulso),
                (rect.right + 4, rect.bottom - 34, THEME.yellow, 10 * pulso),
                (rect.right + 24, rect.top + 10, THEME.white, 8 * pulso),
            )
            for sx, sy, sc, sr in sparks:
                pts_s = [
                    (sx, sy - sr), (sx + sr * 0.38, sy - sr * 0.32),
                    (sx + sr, sy), (sx + sr * 0.38, sy + sr * 0.32),
                    (sx, sy + sr), (sx - sr * 0.38, sy + sr * 0.32),
                    (sx - sr, sy), (sx - sr * 0.38, sy - sr * 0.32),
                ]
                pygame.draw.polygon(sup, sc, pts_s)

    def _desenhar_letras(self, sup: pygame.Surface, area: pygame.Rect,
                         estado: GameState, t_agora: float) -> None:
        self._painel_chanfrado(sup, area, THEME.white, THEME.black, corte=20, largura_borda=3)

        cx = area.centerx
        if not estado.lyrics:
            self._texto(sup, "MODO INSTRUMENTAL", (cx, area.centery - 14), "titulo", THEME.black, centro=True)
            self._texto(sup, "ACOMPANHE AS BARRAS DE TOM NA PISTA", (cx, area.centery + 20), "normal", THEME.grey, centro=True)
            return

        frases = estado.lyrics
        inicios = [f.start_s for f in frases]
        idx = max(0, bisect_right(inicios, t_agora) - 1)
        atual: LyricPhrase | None = frases[idx]
        if t_agora > atual.end_s + 0.6:
            idx += 1
            atual = frases[idx] if idx < len(frases) else None
        proxima = frases[idx + 1] if atual is not None and idx + 1 < len(frases) else None

        if atual is None:
            self._texto(sup, "FIM DA LETRA", (cx, area.centery), "titulo", THEME.grey, centro=True)
            return

        lin_y = area.top + int(area.height * 0.56)
        espera = atual.start_s - t_agora
        if espera > 3.5:
            preview = _truncar_texto(self._fontes["media"],
                                     "".join(tok.text for tok in atual.tokens).strip(), area.width - 90)
            self._desenhar_pill(sup, f"INSTRUMENTAL  •  PRÓXIMO VERSO EM {espera:.1f} s",
                                (cx, area.top + int(area.height * 0.28)), THEME.black, THEME.yellow, THEME.black, centro=True)
            pygame.draw.line(sup, THEME.black, (area.left + 38, lin_y), (area.right - 38, lin_y), 3)
            self._texto(sup, "PRÓXIMA", (area.left + 38, lin_y + 10), "pequena", THEME.red)
            self._texto(sup, preview, (cx, lin_y + (area.bottom - lin_y) // 2 + 2), "media", THEME.grey, centro=True)
            return

        # Karaokê arcade: sílabas cantadas em vermelho, ativa em caixa amarela inclinada com borda preta.
        fonte = self._fontes["grande"]
        render_tokens = []
        largura_total = 0
        for tok in atual.tokens:
            lead = len(tok.text) - len(tok.text.lstrip(" "))
            esp_w = fonte.size(tok.text[:lead])[0] if lead else 0
            corpo = tok.text[lead:]
            if t_agora >= tok.end_s:
                surf_base = fonte.render(corpo, True, THEME.red)
                surf_fill = None
                prog = 1.0
                ativo = False
            elif t_agora >= tok.start_s:
                surf_base = fonte.render(corpo, True, THEME.black)
                surf_fill = fonte.render(corpo, True, THEME.red)
                dur_tok = max(0.04, tok.end_s - tok.start_s)
                prog = min(1.0, max(0.0, (t_agora - tok.start_s) / dur_tok))
                ativo = True
            else:
                surf_base = fonte.render(corpo, True, THEME.black)
                surf_fill = None
                prog = 0.0
                ativo = False
            render_tokens.append((esp_w, surf_base, surf_fill, prog, ativo))
            largura_total += esp_w + surf_base.get_width()

        x0_tok = max(area.left + 34, cx - largura_total // 2)
        y = area.top + max(10, (lin_y - area.top - fonte.get_height()) // 2)
        sup.set_clip(area.inflate(-28, -4))
        # Passada 1: caixas amarelas inclinadas das sílabas ativas (atrás de todas as letras).
        x = x0_tok
        for esp_w, surf_base, _surf_fill, _prog, ativo in render_tokens:
            x += esp_w
            if ativo and surf_base.get_width() > 0:
                caixa = pygame.Rect(x - 6, y - 3, surf_base.get_width() + 12, surf_base.get_height() + 6)
                pts_c = _poligono_inclinado(caixa, 6)
                pygame.draw.polygon(sup, THEME.yellow, pts_c)
                pygame.draw.polygon(sup, THEME.black, pts_c, width=3)
            x += surf_base.get_width()
        # Passada 2: texto completo + preenchimento progressivo em vermelho.
        x = x0_tok
        for esp_w, surf_base, surf_fill, prog, _ativo in render_tokens:
            x += esp_w
            sup.blit(surf_base, (x, y))
            if surf_fill is not None and prog > 0.0 and surf_base.get_width() > 0:
                larg_p = max(2, int(surf_base.get_width() * prog))
                sup.blit(surf_fill, (x, y), area=pygame.Rect(0, 0, larg_p, surf_base.get_height()))
            x += surf_base.get_width()
        sup.set_clip(None)

        pygame.draw.line(sup, THEME.black, (area.left + 38, lin_y), (area.right - 38, lin_y), 3)
        if proxima is not None:
            prox_txt = _truncar_texto(self._fontes["media"],
                                      "".join(tok.text for tok in proxima.tokens).strip(), area.width - 170)
            self._texto(sup, "PRÓXIMA", (area.left + 38, lin_y + 8), "pequena", THEME.red)
            self._texto(sup, prox_txt, (cx, lin_y + (area.bottom - lin_y) // 2 + 4), "media", THEME.grey, centro=True)

    def _desenhar_feedback_pop(self, sup: pygame.Surface, estado: GameState,
                               area: pygame.Rect, agora: float) -> None:
        """"PERFEITO!/ÓTIMO!/ERROU" arcade que salta próximo ao cursor da voz."""
        if estado.feedback is None or estado.feedback_note_index is None or self._cursor_xy is None:
            return
        t = agora - self._fb_t0
        if t < 0.0 or t > 1.4:
            return
        rot, cor, cor_sombra = {
            Category.PERFEITO: ("PERFEITO!", THEME.yellow, THEME.red),
            Category.BOM: ("ÓTIMO!", THEME.orange, THEME.black),
            Category.ERROU: ("ERROU", THEME.red, THEME.black),
        }[estado.feedback]
        fonte = self._fontes["titulo"]
        txt = fonte.render(rot, True, cor)
        shad = fonte.render(rot, True, cor_sombra)
        borda_p = fonte.render(rot, True, THEME.black)
        base = pygame.Surface((txt.get_width() + 8, txt.get_height() + 8), pygame.SRCALPHA)
        base.blit(shad, (4, 4))
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            base.blit(borda_p, (1 + dx, 1 + dy))
        base.blit(txt, (1, 1))
        esc = 1.0 if (self._dt == 0.0 or t >= ANIM.pop_s) else lerp(0.45, 1.0, ease_out_back(t / ANIM.pop_s))
        tam = (max(1, int(base.get_width() * esc)), max(1, int(base.get_height() * esc)))
        img = pygame.transform.smoothscale(base, tam)
        if t > 1.0:
            img.set_alpha(int(255 * (1.0 - (t - 1.0) / 0.4)))
        cx, cy = self._cursor_xy
        pos = img.get_rect(midleft=(cx + 34, cy - 38))
        pos.right = min(pos.right, area.right - 12)
        pos.top = max(area.top + 12, min(pos.top, area.bottom - pos.height - 12))
        sup.blit(img, pos)

    def _atualizar_particulas(self, sup: pygame.Surface, emitir: bool,
                              px: int, py: int, cor: tuple[int, int, int]) -> None:
        agora = self._agora()
        dt = min(0.05, max(0.001, agora - self._ultimo_tick_part))
        self._ultimo_tick_part = agora

        if emitir and len(self._particulas) < 28:
            ang = ((self._fase_efeito * 7.3) % 1.0 - 0.5) * 1.6
            cor_p = THEME.yellow if len(self._particulas) % 3 == 0 else (THEME.pink if len(self._particulas) % 3 == 1 else THEME.white)
            self._particulas.append(_Particula(
                x=float(px), y=float(py),
                vx=-115.0 - 55.0 * abs(math.cos(ang)),
                vy=math.sin(ang) * 95.0,
                vida=0.35, vida_max=0.35, cor=cor_p, raio=6.0,
            ))

        vivas: list[_Particula] = []
        for pt in self._particulas:
            pt.vida -= dt
            if pt.vida <= 0:
                continue
            pt.x += pt.vx * dt
            pt.y += pt.vy * dt
            alpha_f = pt.vida / pt.vida_max
            r = max(2.0, pt.raio * alpha_f)
            sx, sy = pt.x, pt.y
            pts = [
                (sx, sy - r), (sx + r * 0.35, sy - r * 0.35),
                (sx + r, sy), (sx + r * 0.35, sy + r * 0.35),
                (sx, sy + r), (sx - r * 0.35, sy + r * 0.35),
                (sx - r, sy), (sx - r * 0.35, sy - r * 0.35),
            ]
            pygame.draw.polygon(sup, pt.cor, pts)
            vivas.append(pt)
        self._particulas = vivas

    def _desenhar_piano_roll(self, sup: pygame.Surface, area: pygame.Rect,
                             estado: GameState, t_agora: float) -> None:
        # Pista arcade em largura total com bordas amarelas grossas em cima e embaixo
        pygame.draw.rect(sup, THEME.lane_bg, area)
        plot, midi_lo, midi_hi, span_midi = self._calcular_layout_pista(area, estado)

        def midi_para_y(midi_val: float) -> float:
            return self._midi_para_y(midi_val, plot, midi_lo, span_midi)

        # Faixas sutis por semitom + grade horizontal arcade
        sup.set_clip(plot)
        for m in range(midi_lo, midi_hi + 1):
            y0 = int(round(midi_para_y(m + 1)))
            y1 = int(round(midi_para_y(m)))
            if m % 12 in NOTAS_ACIDENTADAS:
                pygame.draw.rect(sup, THEME.lane_sharp, (plot.left, y0, plot.width, max(1, y1 - y0)))
            if m % 12 == 0:
                pygame.draw.line(sup, THEME.lane_line, (plot.left, y1), (plot.right, y1), 2)
            elif m % 12 in (4, 7):
                pygame.draw.line(sup, (32, 22, 28), (plot.left, y1), (plot.right, y1), 1)

        sup.set_clip(None)
        for m in range(midi_lo, midi_hi + 1):
            if m % 12 == 0:
                y = int(round(midi_para_y(m + 0.5)))
                if plot.top + 6 <= y <= plot.bottom - 6:
                    self._texto(sup, rotulo_nota(m), (area.left + 12, y - 7), "pequena", THEME.grey)

        span_t = self._janela_passado_s + self._janela_futuro_s
        t_esq = t_agora - self._janela_passado_s
        t_dir = t_agora + self._janela_futuro_s
        px_per_s = plot.width / span_t
        # Posição fixa da agulha (inteiro constante: nunca oscila).
        x_agora = plot.left + int(round(plot.width * (self._janela_passado_s / span_t)))

        def tempo_para_x(t: float) -> int:
            return x_agora + int(round((t - t_agora) * px_per_s))

        sup.set_clip(plot)

        # Grade vertical de tempo (0,5 s)
        t_grade = math.floor(t_esq * 2.0) / 2.0
        while t_grade <= t_dir:
            xg = tempo_para_x(t_grade)
            cor_g = (44, 30, 38) if abs(t_grade - round(t_grade)) < 1e-6 else (24, 16, 20)
            pygame.draw.line(sup, cor_g, (xg, plot.top), (xg, plot.bottom), 1)
            t_grade += 0.5

        resultados = {r.note_index: r for r in estado.note_results}
        altura_barra = max(12, min(30, int(plot.height / span_midi * 0.92)))

        # Brilho dourado arcade atrás da barra ativa quando a voz está acertando
        tol_perf = max(10.0, estado.perfect_cents)
        tol_bom = max(tol_perf, estado.good_cents)
        afinado_agora = estado.error_cents is not None and abs(estado.error_cents) <= tol_perf
        quase_agora = estado.error_cents is not None and abs(estado.error_cents) <= tol_bom

        if estado.expected_note_index is not None and (afinado_agora or quase_agora):
            if 0 <= estado.expected_note_index < len(estado.reference_notes):
                nota_at = estado.reference_notes[estado.expected_note_index]
                ay = int(round(midi_para_y(nota_at.midi_note + 0.5))) - altura_barra // 2
                glow = pygame.Surface((140, altura_barra + 36), pygame.SRCALPHA)
                cor_gl = (*THEME.yellow, 95) if afinado_agora else (*THEME.orange, 75)
                pygame.draw.polygon(glow, cor_gl, [(0, 0), (140, 0), (112, glow.get_height()), (28, glow.get_height())])
                sup.blit(glow, (x_agora - 70, ay - 18))

        for idx, nota in enumerate(estado.reference_notes):
            if nota.end_s < t_esq or nota.start_s > t_dir:
                continue
            x0 = tempo_para_x(nota.start_s)
            w_bar = max(6, int(round(nota.duration_s * px_per_s)))
            yc = int(round(midi_para_y(nota.midi_note + 0.5)))
            rect = pygame.Rect(x0, yc - altura_barra // 2, w_bar, altura_barra)
            res = resultados.get(idx)
            ativo_bar = idx == estado.expected_note_index
            passada = nota.end_s < t_agora and not ativo_bar
            if res is not None:
                cor = {Category.PERFEITO: THEME.yellow,
                       Category.BOM: THEME.orange,
                       Category.ERROU: (165, 36, 58)}[res.category]
            elif ativo_bar:
                cor = THEME.yellow
            elif passada:
                cor = THEME.grey_past
            else:
                cor = THEME.pink

            sk = min(12, max(0, rect.width // 4))
            pts_bar = _poligono_inclinado(rect, skew=sk)
            cor_borda_bar = THEME.black if not (passada and res is None) else (40, 30, 36)
            pygame.draw.polygon(sup, THEME.black, [(px + 3, py + 3) for px, py in pts_bar])
            pygame.draw.polygon(sup, cor, pts_bar)
            pygame.draw.polygon(sup, cor_borda_bar, pts_bar, width=4 if ativo_bar else 3)
            if rect.width >= 38 and altura_barra >= 14:
                cor_lbl = THEME.black if cor in (THEME.yellow, THEME.orange, THEME.pink) else THEME.white
                self._texto(sup, rotulo_nota(nota.midi_note),
                            (rect.left + sk + 6, rect.centery - 7), "pequena", cor_lbl)

        # Trilha de voz (timestamps reais em pitch_history, deslocamento consistente + filtro antispike)
        midi_centro = self._midi_centro_musica(estado)
        desloc_oitava = self._oitava_visual_consistente(estado, midi_centro, t_agora)
        segs_brutos: list[tuple[list[tuple[float, float]], bool]] = []
        atual_seg: list[tuple[float, float]] = []
        t_anterior: float | None = None
        for ts, f0 in estado.pitch_history:
            if ts < t_esq - 0.1 or ts > t_dir + 0.1:
                continue
            if f0 is None or (t_anterior is not None and ts - t_anterior > 2.5 * self.salto_s):
                if atual_seg:
                    segs_brutos.append((atual_seg, True))
                    atual_seg = []
                t_anterior = ts
                continue
            atual_seg.append((ts, _hz_para_midi_visual(f0, self.tuning_a4_hz) + desloc_oitava))
            t_anterior = ts
        if atual_seg:
            segs_brutos.append((atual_seg, estado.display_f0_hz is None))

        def _processar_segmento_visual(
            seg_pts: list[tuple[float, float]],
            encerrado: bool,
        ) -> list[tuple[float, float]]:
            suaves = self._suavizar_spikes_visuais([m for _, m in seg_pts])
            alinhados: list[tuple[float, float]] = []
            desloc_seg = 0.0
            for (ts_p, _), m_suave in zip(seg_pts, suaves):
                ref_ts = self._nota_referencia_em(estado, ts_p)
                m_cand = self._ajustar_oitava_se_afinado(m_suave, ref_ts)
                novo_desloc = round((m_cand - m_suave) / 12.0) * 12.0
                if ref_ts is not None and novo_desloc != 0.0:
                    desloc_seg = novo_desloc
                elif desloc_seg != 0.0 and novo_desloc == 0.0:
                    m_mantido = m_suave + desloc_seg
                    if alinhados and abs(m_mantido - alinhados[-1][1]) <= 4.0:
                        m_cand = m_mantido
                    else:
                        desloc_seg = 0.0
                alinhados.append((ts_p, m_cand))
            return self._cortar_spike_final_segmento(alinhados, encerrado=encerrado)

        segmentos: list[list[tuple[int, int]]] = []
        m_ultimo_seg: float | None = None
        ultimo_seg_ativo_limpo: list[tuple[float, float]] | None = None
        for seg_raw, encerrado in segs_brutos:
            limpos = _processar_segmento_visual(seg_raw, encerrado)
            if not encerrado:
                ultimo_seg_ativo_limpo = limpos
            pts: list[tuple[int, int]] = []
            m_prev: float | None = None
            for ts, m_vis in limpos:
                if m_prev is not None and abs(m_vis - m_prev) >= 8.0:
                    if pts:
                        segmentos.append(pts)
                        pts = []
                py_raw = int(round(midi_para_y(m_vis + 0.5)))
                py_clamped = min(plot.bottom - 6, max(plot.top + 6, py_raw))
                pts.append((tempo_para_x(ts), py_clamped))
                m_prev = m_vis
                m_ultimo_seg = m_vis
            if pts:
                segmentos.append(pts)

        for seg in segmentos:
            if len(seg) >= 2:
                pygame.draw.lines(sup, THEME.black, False, seg, 9)
                pygame.draw.lines(sup, THEME.white, False, seg, 4)
            elif len(seg) == 1:
                pygame.draw.circle(sup, THEME.black, seg[0], 6)
                pygame.draw.circle(sup, THEME.white, seg[0], 4)

        # Agulha fixa arcade (preto + branco)
        pygame.draw.line(sup, THEME.black, (x_agora, plot.top), (x_agora, plot.bottom), 10)
        pygame.draw.line(sup, THEME.white, (x_agora, plot.top), (x_agora, plot.bottom), 4)

        # Cursor vivo da voz posicionado exatamente na agulha (sem spike descendente ao parar de falar)
        emitir_part = False
        py_cursor = plot.centery
        cor_cursor = THEME.red
        self._cursor_xy = None
        if estado.display_f0_hz is not None:
            m_cursor = _hz_para_midi_visual(estado.display_f0_hz, self.tuning_a4_hz) + desloc_oitava
            if (
                ultimo_seg_ativo_limpo
                and estado.observation_time_s is not None
                and abs(segs_brutos[-1][0][-1][0] - estado.observation_time_s) <= 1e-4
                and abs(segs_brutos[-1][0][-1][1] - m_cursor) <= 1e-4
            ):
                m_vis = ultimo_seg_ativo_limpo[-1][1]
            elif segs_brutos and not segs_brutos[-1][1]:
                seg_cursor = segs_brutos[-1][0][-11:] + [(t_agora, m_cursor)]
                m_vis = _processar_segmento_visual(seg_cursor, False)[-1][1]
            else:
                ref_agora = (
                    estado.expected_midi_note
                    if estado.expected_midi_note is not None
                    else self._nota_referencia_em(estado, t_agora)
                )
                m_vis = self._ajustar_oitava_se_afinado(m_cursor, ref_agora)
            py_raw = int(round(midi_para_y(m_vis + 0.5)))
            py_cursor = min(plot.bottom - 6, max(plot.top + 6, py_raw))
            afinado = estado.error_cents is not None and abs(estado.error_cents) <= tol_perf
            quase = estado.error_cents is not None and abs(estado.error_cents) <= tol_bom
            cor_cursor = THEME.red if afinado else THEME.orange if quase else THEME.pink
            emitir_part = afinado and estado.expected_midi_note is not None
            self._cursor_xy = (x_agora, py_cursor)

            # Liga suavemente a última amostra observada até a agulha atual.
            if segmentos and segmentos[-1] and (m_ultimo_seg is None or abs(m_vis - m_ultimo_seg) < 8.0):
                ult_x, ult_y = segmentos[-1][-1]
                if ult_x < x_agora:
                    pygame.draw.line(sup, THEME.black, (ult_x, ult_y), (x_agora, py_cursor), 9)
                    pygame.draw.line(sup, THEME.white, (ult_x, ult_y), (x_agora, py_cursor), 4)

            # Indicador circular de alto contraste (alvo arcade)
            pygame.draw.circle(sup, THEME.black, (x_agora, py_cursor), 15)
            pygame.draw.circle(sup, cor_cursor, (x_agora, py_cursor), 11)
            pygame.draw.circle(sup, THEME.white, (x_agora, py_cursor), 11, width=3)
            pygame.draw.circle(sup, THEME.white, (x_agora, py_cursor), 4)

        self._atualizar_particulas(sup, emitir_part, x_agora, py_cursor, cor_cursor)
        sup.set_clip(None)

        # Trilhos amarelos grossos em cima e embaixo + seta vermelha sobre a agulha
        pygame.draw.line(sup, THEME.yellow, (area.left, area.top), (area.right, area.top), 6)
        pygame.draw.line(sup, THEME.yellow, (area.left, area.bottom), (area.right, area.bottom), 6)
        tri = [(x_agora - 15, area.top - 2), (x_agora + 15, area.top - 2), (x_agora, area.top + 18)]
        pygame.draw.polygon(sup, THEME.red, tri)
        pygame.draw.polygon(sup, THEME.black, tri, width=3)

        if estado.phase is Phase.COUNT_IN and estado.count_in_remaining_s is not None:
            self._desenhar_pill(sup, f"PREPARE-SE... {estado.count_in_remaining_s:.1f} s",
                                plot.center, THEME.black, THEME.yellow, THEME.yellow, centro=True, fonte="titulo")

    def _desenhar_rodape(self, sup: pygame.Surface, rodape: pygame.Rect, estado: GameState) -> None:
        self._painel_chanfrado(sup, rodape, THEME.dark, THEME.black, corte=12, largura_borda=2, sombra=True)

        esperada = rotulo_nota(estado.expected_midi_note)
        cantada = rotulo_nota(estado.nearest_midi_note)
        hz_txt = f"{estado.display_f0_hz:.1f} Hz" if estado.display_f0_hz is not None else "-- Hz"

        x0 = rodape.left + 22
        lbl_y = rodape.centery - self._fontes["pequena"].get_height() // 2
        pill_y = rodape.centery - (self._fontes["normal"].get_height() + 10) // 2
        self._texto(sup, "ALVO", (x0, lbl_y), "pequena", THEME.grey)
        lbl_a_w = self._fontes["pequena"].size("ALVO")[0]
        r_alvo = self._desenhar_pill(sup, esperada, (x0 + lbl_a_w + 8, pill_y),
                                     THEME.black, THEME.yellow, THEME.yellow, fonte="normal")

        vx = r_alvo.right + 16
        self._texto(sup, "VOZ", (vx, lbl_y), "pequena", THEME.grey)
        lbl_v_w = self._fontes["pequena"].size("VOZ")[0]
        voz_ativa = estado.display_f0_hz is not None
        r_voz = self._desenhar_pill(sup, f"{cantada} ({hz_txt})", (vx + lbl_v_w + 8, pill_y),
                                    THEME.black, THEME.pink if voz_ativa else THEME.grey,
                                    THEME.pink if voz_ativa else THEME.grey, fonte="normal")

        # Botão CANCELAR inclinado à direita
        cancel_r = pygame.Rect(rodape.right - 142, rodape.top + 5, 118, rodape.height - 10)
        self._adicionar_botao(sup, cancel_r, "CANCELAR", RequestKind.CANCEL, cor=THEME.red,
                              cor_texto=THEME.white, cor_borda=THEME.black)

        # Afinador simétrico central
        tol_perf = max(10.0, estado.perfect_cents)
        tol_bom = max(tol_perf, estado.good_cents)
        escala_cents = max(100.0, tol_bom * 1.25)
        disp_l = r_voz.right + 18
        disp_r = cancel_r.left - 18
        disp_w = max(120, disp_r - disp_l)
        cx_t = (disp_l + disp_r) // 2
        larg_barra = min(280, max(110, disp_w - 10))
        barra = pygame.Rect(cx_t - larg_barra // 2, rodape.bottom - 18, larg_barra, 12)
        pygame.draw.rect(sup, THEME.black, barra)
        w_bom = min(barra.width - 4, int(barra.width * (tol_bom / escala_cents)))
        w_perf = min(w_bom, int(barra.width * (tol_perf / escala_cents)))
        pygame.draw.rect(sup, (150, 80, 6), (barra.centerx - w_bom // 2, barra.top + 2, w_bom, barra.height - 4))
        pygame.draw.rect(sup, THEME.yellow, (barra.centerx - w_perf // 2, barra.top + 2, w_perf, barra.height - 4))
        pygame.draw.line(sup, THEME.black, (barra.centerx, barra.top), (barra.centerx, barra.bottom), 2)
        pygame.draw.rect(sup, THEME.grey, barra, width=2)

        if estado.error_cents is not None:
            desloc = max(-escala_cents, min(escala_cents, estado.error_cents)) / escala_cents
            marcador_x = int(barra.centerx + desloc * (barra.width // 2 - 7))
            cor_c = (THEME.yellow if abs(estado.error_cents) <= tol_perf
                     else THEME.orange if abs(estado.error_cents) <= tol_bom else THEME.red)
            pygame.draw.circle(sup, THEME.black, (marcador_x, barra.centery), 8)
            pygame.draw.circle(sup, cor_c, (marcador_x, barra.centery), 6)
            pygame.draw.circle(sup, THEME.white, (marcador_x, barra.centery), 6, width=2)
            oitava_diff = (int(round((estado.absolute_error_cents or 0.0) / 1200.0))
                           if estado.absolute_error_cents is not None else 0)
            sufixo_oit = f" ({oitava_diff:+d} OIT)" if oitava_diff != 0 else ""
            dica = ("AFINADO!" if abs(estado.error_cents) <= tol_perf
                    else ("QUASE!" if abs(estado.error_cents) <= tol_bom
                          else ("MAIS AGUDO ↑" if estado.error_cents < 0 else "MAIS GRAVE ↓")))
            cents_txt = f"{dica}{sufixo_oit} ({estado.error_cents:+.0f} cents)"
            cor_lbl = cor_c
        else:
            cents_txt = "AGUARDANDO VOZ / NOTA DE REFERÊNCIA"
            cor_lbl = THEME.grey
        if estado.technical_reason is not None:
            cor_lbl = THEME.red if estado.technical_validity is TechnicalValidity.INVALID else THEME.orange
            cents_txt = f"[{estado.technical_reason.code}] {estado.technical_reason.message}"
        self._texto(sup, _truncar_texto(self._fontes["pequena"], cents_txt, disp_w),
                    (cx_t, rodape.top + 11), "pequena", cor_lbl, centro=True)

    # ------------------------------------------------------------ Resultados
    def _desenhar_resultado(self, sup: pygame.Surface, estado: GameState) -> None:
        w, h = sup.get_size()
        cx = w // 2
        card = pygame.Rect(max(24, cx - 420), max(16, h // 2 - 210), min(840, w - 48), min(420, h - 32))
        res = estado.final_result
        if res is None:
            titulo, cor_faixa = "SESSÃO ENCERRADA", THEME.dark
        elif res.kind is SummaryKind.COMPLETE:
            titulo, cor_faixa = "SHOW FINALIZADO!", THEME.red
        elif res.kind is SummaryKind.PARTIAL:
            titulo, cor_faixa = "PARTIDA CANCELADA", THEME.orange
        else:
            titulo, cor_faixa = "SESSÃO INVÁLIDA", THEME.red

        # Cartão principal branco arcade com cabeçalho vermelho inclinado
        self._painel_chanfrado(sup, card, THEME.white, THEME.black, corte=20, largura_borda=3, sombra=True)
        faixa_top = pygame.Rect(card.left, card.top, card.width, 84)
        pts_top = _poligono_inclinado(faixa_top, skew=THEME.skew)
        pygame.draw.polygon(sup, cor_faixa, pts_top)
        pygame.draw.polygon(sup, THEME.black, pts_top, width=THEME.border_w)

        self._texto(sup, titulo, (cx, faixa_top.top + 28), "hero", THEME.white, centro=True, sombra=True)
        sub_res = f"{estado.player_name.upper()}  •  {estado.song_title.upper()}" if estado.song_title else estado.player_name.upper()
        self._texto(sup, _truncar_texto(self._fontes["media"], sub_res, card.width - 100),
                    (cx, faixa_top.top + 66), "media", THEME.yellow, centro=True, sombra=True)

        extra_y = 0
        if estado.last_rank_position is not None:
            self._desenhar_pill(sup, f"#{estado.last_rank_position} NO RANKING DA MÚSICA!",
                                (cx, faixa_top.bottom + 18), THEME.black, THEME.yellow, THEME.yellow, centro=True)
            extra_y = 22

        if res is not None:
            if res.kind is SummaryKind.INVALID:
                msg = res.reason.message if res.reason else "Falha técnica durante a captura."
                self._texto(sup, f"Motivo: {msg}", (cx, faixa_top.bottom + 72), "media", THEME.red, centro=True)
                self._texto(sup, "Nenhuma pontuação oficial foi atribuída.",
                            (cx, faixa_top.bottom + 106), "normal", THEME.grey, centro=True)
            else:
                pts = res.official_score if res.official_score is not None else res.partial_score
                pts_val = 0.0 if pts is None else pts
                estrelas = 0 if pts is None else min(5, int(pts_val / 180.0))
                for s_i in range(5):
                    sx = cx - 96 + s_i * 48
                    sy = faixa_top.bottom + 34 + extra_y
                    cor_e = THEME.yellow if s_i < estrelas else THEME.grey
                    pygame.draw.polygon(sup, cor_e, _pontos_estrela(sx, sy, 18, 8))
                    pygame.draw.polygon(sup, THEME.black, _pontos_estrela(sx, sy, 18, 8), width=3)

                rank = ("S+" if pts_val >= 950 else "S" if pts_val >= 900 else "A" if pts_val >= 750
                        else "B" if pts_val >= 550 else "C")
                pts_txt = "--" if pts is None else f"{round(pts):d} / 1000"
                acc_txt = "--" if res.accuracy_pct is None else f"{res.accuracy_pct:.1f}%"
                cards_m = [
                    ("PONTUAÇÃO", pts_txt, THEME.yellow, THEME.black),
                    ("AFINAÇÃO", acc_txt, THEME.dark, THEME.yellow),
                    ("MAIOR COMBO", f"x{res.max_combo}", THEME.red, THEME.white),
                    ("RANK", rank, THEME.black, THEME.yellow),
                ]
                cw = min(168, (card.width - 110) // 4)
                x0 = cx - (4 * cw + 30) // 2
                y_cards = faixa_top.bottom + 66 + extra_y
                for i, (r, v, c_bg, c_val) in enumerate(cards_m):
                    box = pygame.Rect(x0 + i * (cw + 10), y_cards, cw, 66)
                    self._painel_chanfrado(sup, box, c_bg, THEME.black, corte=10, largura_borda=2, sombra=True)
                    cor_rot = THEME.dark if c_bg == THEME.yellow else (THEME.yellow if c_bg == THEME.red else THEME.grey)
                    self._texto(sup, r, (box.centerx, box.top + 16), "pequena", cor_rot, centro=True)
                    self._texto(sup, v, (box.centerx, box.top + 44), "media", c_val, centro=True,
                                sombra=(c_val != THEME.black))

            cont = {Category.PERFEITO: 0, Category.BOM: 0, Category.ERROU: 0}
            for nr in res.note_results:
                cont[nr.category] += 1
            y_bar = card.bottom - 108
            self._texto(sup, f"PERFEITO: {cont[Category.PERFEITO]}    •    ÓTIMO: {cont[Category.BOM]}    •    "
                             f"ERROU: {cont[Category.ERROU]}    •    NOTAS: {res.finalized_note_count}/{res.total_note_count}",
                        (cx, y_bar - 14), "pequena", THEME.dark, centro=True)

            total_av = max(1, len(res.note_results))
            bar_w = card.width - 116
            bar_rect = pygame.Rect(cx - bar_w // 2, y_bar + 2, bar_w, 14)
            pygame.draw.rect(sup, THEME.dark, bar_rect)
            bx = bar_rect.left
            for cat, cor_cat in ((Category.PERFEITO, THEME.yellow),
                                 (Category.BOM, THEME.orange),
                                 (Category.ERROU, THEME.red)):
                bw = int(bar_w * cont[cat] / total_av)
                if bw > 0:
                    pygame.draw.rect(sup, cor_cat, (bx, bar_rect.top, bw, bar_rect.height))
                    bx += bw
            pygame.draw.rect(sup, THEME.black, bar_rect, width=3)

        btn_y = card.bottom - 66
        if estado.songs:
            self._adicionar_botao(sup, pygame.Rect(cx - 310, btn_y, 210, 46), "TOCAR NOVAMENTE",
                                  RequestKind.RETRY, cor=THEME.yellow, cor_texto=THEME.black, cor_borda=THEME.black)
            self._adicionar_botao(sup, pygame.Rect(cx - 80, btn_y, 210, 46), "VOLTAR ÀS MÚSICAS",
                                  RequestKind.SELECT_SONG, cor=THEME.red, cor_texto=THEME.white, cor_borda=THEME.black,
                                  payload=estado.selected_song_index)
            self._adicionar_botao(sup, pygame.Rect(cx + 150, btn_y, 150, 46), "SAIR",
                                  RequestKind.CLOSE, cor=THEME.dark, cor_texto=THEME.white, cor_borda=THEME.black)
        else:
            self._adicionar_botao(sup, pygame.Rect(cx - 205, btn_y, 200, 46), "TOCAR NOVAMENTE",
                                  RequestKind.RETRY, cor=THEME.yellow, cor_texto=THEME.black, cor_borda=THEME.black)
            self._adicionar_botao(sup, pygame.Rect(cx + 15, btn_y, 190, 46), "SAIR",
                                  RequestKind.CLOSE, cor=THEME.dark, cor_texto=THEME.white, cor_borda=THEME.black)
