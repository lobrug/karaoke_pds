"""Identidade visual "rhythm arcade": cores, fontes, constantes e animações.

Módulo puramente visual (sem dependência de runtime, áudio, pitch ou pontuação).
Concentra a paleta, as especificações de fonte, as medidas de forma/borda e os
parâmetros de animação baseados em `dt`, além das funções de easing/interpolação
usadas pela interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Cor = tuple[int, int, int]


# --------------------------------------------------------------------------
# Paleta e formas
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ArcadeTheme:
    # Paleta base arcade: preto, amarelo, vermelho/rosa e branco.
    black: Cor = (14, 10, 12)
    yellow: Cor = (255, 214, 10)
    red: Cor = (255, 45, 85)
    pink: Cor = (255, 105, 160)
    orange: Cor = (255, 140, 0)
    white: Cor = (255, 255, 255)
    dark: Cor = (36, 24, 30)
    grey: Cor = (150, 130, 135)
    grey_dim: Cor = (70, 55, 60)
    grey_past: Cor = (95, 70, 80)

    # Fundo
    bg_deep: Cor = (18, 10, 16)
    bg_stage: Cor = (22, 14, 18)
    bg_stripe: Cor = (30, 19, 25)
    lane_bg: Cor = (8, 5, 8)
    lane_line: Cor = (50, 34, 44)

    # Papéis semânticos (nomes mantidos para o restante da interface).
    panel_dark: Cor = (36, 24, 30)
    panel_elevated: Cor = (48, 32, 40)
    lane_sharp: Cor = (14, 9, 13)
    border_subtle: Cor = (150, 130, 135)
    cyan: Cor = (255, 105, 160)        # destaque secundário (rosa)
    magenta: Cor = (255, 45, 85)       # destaque primário (vermelho/rosa)
    violet: Cor = (255, 105, 160)      # notas futuras na pista
    gold: Cor = (255, 140, 0)          # "bom"/atenção
    neon_green: Cor = (255, 214, 10)   # "perfeito"/sucesso
    amber: Cor = (255, 140, 0)
    coral: Cor = (255, 45, 85)         # erro
    text_primary: Cor = (255, 255, 255)
    text_muted: Cor = (150, 130, 135)
    text_dark: Cor = (14, 10, 12)
    shadow: Cor = (14, 10, 12)
    track_palette: tuple[Cor, ...] = (
        (255, 214, 10), (255, 45, 85), (255, 140, 0),
        (255, 105, 160), (255, 255, 255), (255, 80, 40), (255, 170, 60),
    )

    # Geometria
    skew: int = 24                 # inclinação padrão dos painéis grandes
    skew_small: int = 10           # inclinação de botões/etiquetas
    border_w: int = 5              # borda grossa de painéis principais
    border_w_thin: int = 3         # borda de itens secundários
    shadow_offset: int = 7         # sombra dura (preto) deslocada


THEME = ArcadeTheme()


# --------------------------------------------------------------------------
# Fontes (somente fontes de sistema do Pygame)
# --------------------------------------------------------------------------

FONTE_DISPLAY = "arialblack,impact,arial"
FONTE_UI = "arial"

# nome -> (família, tamanho, negrito, itálico)
FONTES: dict[str, tuple[str, int, bool, bool]] = {
    "hero": (FONTE_DISPLAY, 40, True, False),
    "combo_num": (FONTE_DISPLAY, 62, True, False),
    "titulo": (FONTE_DISPLAY, 26, True, False),
    "placar": (FONTE_DISPLAY, 34, True, False),
    "grande": (FONTE_DISPLAY, 28, True, False),
    "item": (FONTE_DISPLAY, 19, True, False),
    "media": (FONTE_UI, 17, True, False),
    "normal": (FONTE_UI, 14, True, False),
    "pequena": (FONTE_UI, 11, True, False),
}


# --------------------------------------------------------------------------
# Parâmetros de animação (todos em segundos ou 1/s)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class AnimParams:
    max_dt: float = 0.10            # limita saltos de tempo (janela arrastada etc.)
    taxa_destaque: float = 20.0     # suavização exponencial do destaque do seletor
    taxa_scroll: float = 14.0       # suavização exponencial do scroll da lista
    taxa_hover: float = 22.0        # suavização do hover de botões
    detalhe_s: float = 0.22         # troca do painel de detalhes
    detalhe_slide_px: int = 44      # deslocamento horizontal do painel ao trocar
    transicao_s: float = 0.30       # troca de tela (menu <-> jogo <-> resultado)
    toque_s: float = 0.22           # feedback ao clicar em botões
    confirmar_s: float = 0.30       # flash ao confirmar música (JOGAR)
    pop_s: float = 0.30             # "pop" de feedback PERFEITO/ÓTIMO/ERROU
    combo_pop_s: float = 0.25       # "pop" do número de combo ao subir


ANIM = AnimParams()


# --------------------------------------------------------------------------
# Easing e interpolação
# --------------------------------------------------------------------------

def limitar(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_cor(a: Cor, b: Cor, t: float) -> Cor:
    t = limitar(t)
    return (int(a[0] + (b[0] - a[0]) * t),
            int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t))


def ease_out_cubic(t: float) -> float:
    t = limitar(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = limitar(t)
    return 4 * t * t * t if t < 0.5 else 1.0 - ((-2 * t + 2) ** 3) / 2.0


def ease_out_back(t: float, sobra: float = 1.70158) -> float:
    t = limitar(t)
    c3 = sobra + 1.0
    return 1.0 + c3 * (t - 1.0) ** 3 + sobra * (t - 1.0) ** 2


def aproximar(atual: float, alvo: float, taxa: float, dt: float) -> float:
    """Aproximação exponencial independente de FPS (suavização baseada em `dt`)."""
    if dt <= 0.0:
        return atual
    return atual + (alvo - atual) * (1.0 - math.exp(-taxa * dt))
