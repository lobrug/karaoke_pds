"""Configuração imutável por sessão e políticas de dificuldade.

Depende somente de `src.contracts` e da biblioteca padrão; importar este módulo
não abre dispositivos nem arquivos. Os demais módulos recebem estes parâmetros
por composição em `main.py` e `src/runtime.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

from src.contracts import CONTRACTS_VERSION, EvaluationPolicy


RAIZ_PROJETO = Path(__file__).resolve().parent.parent
ASSETS = RAIZ_PROJETO / "assets"

MODOS_RELOGIO_CONFIG = ("auto", "hardware", "nominal")

DIFICULDADES = ("facil", "medio", "dificil")

POLITICAS_DIFICULDADE: dict[str, EvaluationPolicy] = {
    "facil": EvaluationPolicy(
        policy_id="d04-facil",
        perfect_cents=85.0,
        good_cents=175.0,
        onset_cents=175.0,
        onset_frames=2,
        onset_window_s=0.450,
        perfect_coverage=0.40,
        perfect_ratio=0.20,
        perfect_onset_s=0.300,
        good_coverage=0.15,
        good_onset_s=0.450,
        grace_margin_s=0.120,
    ),
    "medio": EvaluationPolicy(
        policy_id="d04-medio",
        perfect_cents=55.0,
        good_cents=125.0,
        onset_cents=125.0,
        onset_frames=2,
        onset_window_s=0.350,
        perfect_coverage=0.52,
        perfect_ratio=0.30,
        perfect_onset_s=0.220,
        good_coverage=0.22,
        good_onset_s=0.350,
        grace_margin_s=0.085,
    ),
    "dificil": EvaluationPolicy(
        policy_id="d04-1.0",
        perfect_cents=25.0,
        good_cents=50.0,
        onset_cents=50.0,
        onset_frames=3,
        onset_window_s=0.150,
        perfect_coverage=0.80,
        perfect_ratio=0.60,
        perfect_onset_s=0.080,
        good_coverage=0.50,
        good_onset_s=0.150,
        grace_margin_s=0.0,
    ),
}


@dataclass(frozen=True, slots=True)
class Config:
    contracts_version: str = CONTRACTS_VERSION

    # Parâmetros de captura e processamento digital de sinais.
    taxa: int = 16_000
    janela: int = 1_024
    salto: int = 256
    bloco: int = 256
    capacidade_blocos: int = 8
    filtro_min_hz: float = 80.0
    filtro_max_hz: float = 1_200.0
    ordem_filtro: int = 4
    f0_min_hz: float = 80.0
    f0_max_hz: float = 1_000.0
    limiar_yin: float = 0.15
    limiar_energia_dbfs: float = -45.0
    delta_s: float = 0.0
    tolerancia_relogio_s: float = 0.001

    # Dispositivo de áudio (None usa o padrão do sistema).
    dispositivo: object = None
    latencia_dispositivo: object = "low"
    modo_relogio: str = "auto"

    # Referência musical e avaliação.
    tuning_a4_hz: float = 440.0
    midi_min: int = 40   # ~82 Hz, dentro de 80–1.000 Hz.
    midi_max: int = 83   # ~988 Hz.
    primeira_nota_min_s: float = 0.25
    dificuldade: str = "medio"
    politica: EvaluationPolicy | None = None

    # Ciclo de vida, interface e caminhos padrão.
    contagem_s: float = 1.0
    drenagem_max_s: float = 2.0
    historico_s: float = 5.0
    capacidade_pedidos: int = 8
    player_name: str = "Jogador"
    key_shift: int = 0
    guide_enabled: bool = False
    ranking_path: Path = ASSETS / "ranking.json"
    melodia_path: Path = ASSETS / "melody.json"
    acompanhamento_path: Path = ASSETS / "demo.wav"

    def __post_init__(self) -> None:
        if self.dificuldade not in DIFICULDADES:
            raise ValueError(f"dificuldade deve ser uma de {DIFICULDADES}.")
        if self.politica is None:
            object.__setattr__(self, "politica", POLITICAS_DIFICULDADE[self.dificuldade])
        inteiros = ("taxa", "janela", "salto", "bloco", "capacidade_blocos", "ordem_filtro",
                    "capacidade_pedidos")
        for nome in inteiros:
            valor = getattr(self, nome)
            if isinstance(valor, bool) or not isinstance(valor, int) or valor <= 0:
                raise ValueError(f"{nome} deve ser inteiro positivo.")
        if self.salto > self.janela:
            raise ValueError("Salto maior que a janela.")
        reais = ("filtro_min_hz", "filtro_max_hz", "f0_min_hz", "f0_max_hz", "limiar_yin",
                 "limiar_energia_dbfs", "delta_s", "tolerancia_relogio_s", "tuning_a4_hz",
                 "primeira_nota_min_s", "contagem_s", "drenagem_max_s", "historico_s")
        for nome in reais:
            if not math.isfinite(getattr(self, nome)):
                raise ValueError(f"{nome} deve ser finito.")
        if not 0 < self.f0_min_hz < self.f0_max_hz < self.taxa / 2:
            raise ValueError("Faixa de F0 incompatível.")
        if not 0 <= self.midi_min < self.midi_max <= 127:
            raise ValueError("Faixa MIDI inválida.")
        if isinstance(self.key_shift, bool) or not isinstance(self.key_shift, int) or not -6 <= self.key_shift <= 6:
            raise ValueError("key_shift deve estar entre -6 e 6.")
        if self.modo_relogio not in MODOS_RELOGIO_CONFIG:
            raise ValueError(f"modo_relogio deve ser um de {MODOS_RELOGIO_CONFIG}.")
        if self.contagem_s < 0 or self.drenagem_max_s <= 0 or self.historico_s <= 0:
            raise ValueError("Durações de ciclo de vida inválidas.")
        if self.tuning_a4_hz <= 0 or self.tolerancia_relogio_s < 0:
            raise ValueError("Afinação/tolerância inválidas.")

    @property
    def salto_s(self) -> float:
        return self.salto / self.taxa

    @property
    def meia_celula_s(self) -> float:
        """Meia célula de observação: cada PitchFrame cobre [t-H/2F_s, t+H/2F_s)."""
        return self.salto / (2 * self.taxa)

    def com(self, **campos) -> "Config":
        if "dificuldade" in campos and "politica" not in campos:
            campos["politica"] = POLITICAS_DIFICULDADE[campos["dificuldade"]]
        return replace(self, **campos)


PADRAO = Config()
