"""Tipos imutáveis compartilhados entre os módulos do sistema.

Depende exclusivamente da biblioteca padrão; importar este módulo não abre
dispositivos nem arquivos. Todos os objetos publicados são imutáveis
(dataclasses congeladas e tuplas): `src/pitch.py` produz `PitchFrame`;
`src/music.py` produz `ReferenceNote`, `NoteResult` e `FinalResult`;
`src/runtime.py` produz `GameState` e `RequestRecord`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from numbers import Integral, Real


CONTRACTS_VERSION = "1.0"


# --------------------------------------------------------------------------
# Validação auxiliar
# --------------------------------------------------------------------------

def _texto(valor, nome: str) -> None:
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"{nome} deve ser texto não vazio.")


def _inteiro(valor, nome: str, minimo: int | None = 0, maximo: int | None = None) -> None:
    if isinstance(valor, bool) or not isinstance(valor, Integral):
        raise ValueError(f"{nome} deve ser inteiro.")
    if minimo is not None and valor < minimo:
        raise ValueError(f"{nome} deve ser >= {minimo}.")
    if maximo is not None and valor > maximo:
        raise ValueError(f"{nome} deve ser <= {maximo}.")


def _real(valor, nome: str, opcional: bool = False) -> None:
    if valor is None and opcional:
        return
    if isinstance(valor, bool) or not isinstance(valor, Real) or not math.isfinite(valor):
        raise ValueError(f"{nome} deve ser real finito.")


def _faixa(valor, nome: str, minimo: float, maximo: float, opcional: bool = False) -> None:
    _real(valor, nome, opcional)
    if valor is not None and not minimo <= valor <= maximo:
        raise ValueError(f"{nome} deve estar em [{minimo}, {maximo}].")


def validar_voz(f0_hz, is_voiced, confidence) -> None:
    """Invariantes comuns de presença de voz (PitchFrame e ResultadoYIN)."""
    if not isinstance(is_voiced, bool):
        raise ValueError("is_voiced deve ser booleano.")
    if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError("confidence deve estar em [0, 1] ou ser None.")
    if is_voiced:
        if f0_hz is None or not math.isfinite(f0_hz) or f0_hz <= 0:
            raise ValueError("Voz presente exige F0 positiva e finita.")
    elif f0_hz is not None:
        raise ValueError("Ausência de voz exige F0 ausente.")


# --------------------------------------------------------------------------
# Enumerações
# --------------------------------------------------------------------------

class Phase(str, Enum):
    IDLE = "idle"
    PREPARING = "preparing"
    COUNT_IN = "count_in"
    RUNNING = "running"
    DRAINING = "draining"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    ERROR = "error"
    CLOSING = "closing"
    CLOSED = "closed"


ACTIVE_PHASES = frozenset({Phase.PREPARING, Phase.COUNT_IN, Phase.RUNNING, Phase.DRAINING})
TERMINAL_PHASES = frozenset({Phase.FINISHED, Phase.CANCELLED, Phase.ERROR})


class TechnicalValidity(str, Enum):
    NOT_STARTED = "not_started"
    VALID = "valid"
    INVALID = "invalid"


class Continuity(str, Enum):
    CONTINUOUS = "continuous"
    WARMING_UP = "warming_up"
    BROKEN = "broken"


class Category(str, Enum):
    PERFEITO = "Perfeito"
    BOM = "Bom"
    ERROU = "Errou"


class SummaryKind(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    INVALID = "invalid"


class RequestKind(str, Enum):
    START = "start"
    CANCEL = "cancel"
    RETRY = "retry"
    CLOSE = "close"
    PREV_SONG = "prev_song"
    NEXT_SONG = "next_song"
    SELECT_SONG = "select_song"
    SET_DIFFICULTY = "set_difficulty"
    SET_KEY_SHIFT = "set_key_shift"
    SET_PLAYER_NAME = "set_player_name"
    TOGGLE_GUIDE = "toggle_guide"
    SET_LATENCY_MS = "set_latency_ms"
    CALIBRATE_LATENCY = "calibrate_latency"


# --------------------------------------------------------------------------
# Diagnóstico
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Motivo:
    """Diagnóstico `motivo?`: código estável e mensagem legível."""

    code: str
    message: str

    def __post_init__(self) -> None:
        _texto(self.code, "code")
        _texto(self.message, "message")


# --------------------------------------------------------------------------
# Observação acústica (PitchFrame)
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PitchFrame:
    """Observação acústica no tempo musical, uma por salto H.

    `f0_hz` preserva a estimativa pura utilizada na avaliação musical, enquanto
    `display_f0_hz` armazena a versão suavizada exclusivamente para exibição.
    """

    session_id: str
    sequence: int
    timestamp_s: float
    f0_hz: float | None
    is_voiced: bool
    confidence: float | None
    continuity: str
    display_f0_hz: float | None

    def __post_init__(self) -> None:
        validar_voz(self.f0_hz, self.is_voiced, self.confidence)
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("session_id deve ser texto não vazio.")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, Integral) or self.sequence < 0:
            raise ValueError("sequence deve ser inteiro não negativo.")
        if not math.isfinite(self.timestamp_s):
            raise ValueError("timestamp_s deve ser finito.")
        if self.continuity not in ("continuous", "warming_up", "broken"):
            raise ValueError("Estado de continuidade inválido.")
        if self.is_voiced:
            if self.continuity != "continuous" or self.f0_hz is None:
                raise ValueError("Pitch válido exige continuidade e F0.")
            if not math.isfinite(self.f0_hz) or self.f0_hz <= 0:
                raise ValueError("F0 deve ser positiva e finita.")
            if (self.display_f0_hz is None or not math.isfinite(self.display_f0_hz)
                    or self.display_f0_hz <= 0):
                raise ValueError("F0 visual deve ser positiva quando há voz.")
        elif self.f0_hz is not None or self.display_f0_hz is not None:
            raise ValueError("Quadro sem voz não pode conter F0.")


# --------------------------------------------------------------------------
# Referência musical e letras sincronizadas
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ReferenceNote:
    start_s: float
    end_s: float
    midi_note: int

    def __post_init__(self) -> None:
        _real(self.start_s, "start_s")
        _real(self.end_s, "end_s")
        _inteiro(self.midi_note, "midi_note", 0, 127)
        if self.start_s < 0:
            raise ValueError("start_s deve ser >= 0.")
        if self.end_s <= self.start_s:
            raise ValueError("end_s deve ser maior que start_s.")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True, slots=True)
class LyricToken:
    """Sílaba ou palavra sincronizada para exibição estilo karaokê/Festival."""

    start_s: float
    end_s: float
    text: str
    phrase_index: int = 0

    def __post_init__(self) -> None:
        _real(self.start_s, "start_s")
        _real(self.end_s, "end_s")
        _inteiro(self.phrase_index, "phrase_index")
        if self.start_s < 0 or self.end_s < self.start_s:
            raise ValueError("Intervalo de sílaba inválido.")
        if not isinstance(self.text, str):
            raise ValueError("text deve ser str.")


@dataclass(frozen=True, slots=True)
class LyricPhrase:
    """Linha de letra composta por tokens ordenados temporalmente."""

    index: int
    start_s: float
    end_s: float
    tokens: tuple[LyricToken, ...]

    def __post_init__(self) -> None:
        _inteiro(self.index, "index")
        _real(self.start_s, "start_s")
        _real(self.end_s, "end_s")
        if not self.tokens or not all(isinstance(t, LyricToken) for t in self.tokens):
            raise ValueError("LyricPhrase exige tokens LyricToken não vazios.")


@dataclass(frozen=True, slots=True)
class Melody:
    """Mapa monofônico validado integralmente por `music.carregar_melodia`."""

    song_id: str
    title: str
    duration_s: float
    tuning_a4_hz: float
    notes: tuple[ReferenceNote, ...]
    schema_version: str = "0.1"
    lyrics: tuple[LyricPhrase, ...] = ()

    def __post_init__(self) -> None:
        _texto(self.song_id, "song_id")
        _texto(self.title, "title")
        _real(self.duration_s, "duration_s")
        _real(self.tuning_a4_hz, "tuning_a4_hz")
        if self.duration_s <= 0 or self.tuning_a4_hz <= 0:
            raise ValueError("Duração e afinação devem ser positivas.")
        if not isinstance(self.notes, tuple) or not self.notes:
            raise ValueError("notes deve ser tupla não vazia.")
        if not all(isinstance(n, ReferenceNote) for n in self.notes):
            raise ValueError("notes deve conter ReferenceNote.")
        if not isinstance(self.lyrics, tuple) or not all(isinstance(p, LyricPhrase) for p in self.lyrics):
            raise ValueError("lyrics deve ser tupla de LyricPhrase.")


# --------------------------------------------------------------------------
# Política de avaliação (parâmetros imutáveis por sessão)
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class EvaluationPolicy:
    policy_id: str = "d04-1.0"
    perfect_cents: float = 25.0
    good_cents: float = 50.0
    onset_cents: float = 50.0
    onset_frames: int = 3
    onset_window_s: float = 0.150
    perfect_coverage: float = 0.80
    perfect_ratio: float = 0.60
    perfect_onset_s: float = 0.080
    good_coverage: float = 0.50
    good_onset_s: float = 0.150
    perfect_weight: float = 1.0
    good_weight: float = 0.6
    miss_weight: float = 0.0
    max_score: float = 1000.0
    grace_margin_s: float = 0.0

    def __post_init__(self) -> None:
        _texto(self.policy_id, "policy_id")
        _inteiro(self.onset_frames, "onset_frames", 1)
        for nome in ("perfect_cents", "good_cents", "onset_cents", "onset_window_s",
                     "perfect_onset_s", "good_onset_s", "max_score"):
            _real(getattr(self, nome), nome)
            if getattr(self, nome) <= 0:
                raise ValueError(f"{nome} deve ser positivo.")
        for nome in ("perfect_coverage", "perfect_ratio", "good_coverage",
                     "perfect_weight", "good_weight", "miss_weight"):
            _faixa(getattr(self, nome), nome, 0.0, 1.0)
        _faixa(self.grace_margin_s, "grace_margin_s", 0.0, 0.25)
        if not self.perfect_cents <= self.good_cents:
            raise ValueError("Tolerância perfeita deve ser <= tolerância boa.")


# --------------------------------------------------------------------------
# Resultados musicais e estado publicado (GameState)
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class NoteResult:
    note_index: int
    category: Category
    policy_id: str
    category_weight: float
    combo_after: int
    expected_duration_s: float
    perfect_duration_s: float
    good_duration_s: float
    coverage_ratio: float
    onset_s: float | None
    onset_error_s: float | None

    def __post_init__(self) -> None:
        _inteiro(self.note_index, "note_index")
        if not isinstance(self.category, Category):
            raise ValueError("category inválida.")
        _texto(self.policy_id, "policy_id")
        _faixa(self.category_weight, "category_weight", 0.0, 1.0)
        _inteiro(self.combo_after, "combo_after")
        _real(self.expected_duration_s, "expected_duration_s")
        if self.expected_duration_s <= 0:
            raise ValueError("expected_duration_s deve ser positivo.")
        _real(self.perfect_duration_s, "perfect_duration_s")
        _real(self.good_duration_s, "good_duration_s")
        if self.perfect_duration_s < 0 or self.good_duration_s < 0:
            raise ValueError("Durações de acerto não podem ser negativas.")
        _faixa(self.coverage_ratio, "coverage_ratio", 0.0, 1.0)
        _real(self.onset_s, "onset_s", opcional=True)
        _real(self.onset_error_s, "onset_error_s", opcional=True)
        if (self.onset_s is None) != (self.onset_error_s is None):
            raise ValueError("onset_s e onset_error_s são ausentes juntos.")


@dataclass(frozen=True, slots=True)
class FinalResult:
    kind: SummaryKind
    session_id: str
    policy_id: str
    official_score: float | None
    partial_score: float | None
    accuracy_pct: float | None
    max_combo: int
    reason: Motivo | None
    finalized_note_count: int
    total_note_count: int
    note_results: tuple[NoteResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SummaryKind):
            raise ValueError("kind inválido.")
        _texto(self.session_id, "session_id")
        _texto(self.policy_id, "policy_id")
        _faixa(self.official_score, "official_score", 0.0, 1000.0, opcional=True)
        _faixa(self.partial_score, "partial_score", 0.0, 1000.0, opcional=True)
        _faixa(self.accuracy_pct, "accuracy_pct", 0.0, 100.0, opcional=True)
        _inteiro(self.max_combo, "max_combo")
        _inteiro(self.finalized_note_count, "finalized_note_count")
        _inteiro(self.total_note_count, "total_note_count")
        if self.finalized_note_count > self.total_note_count:
            raise ValueError("Notas finalizadas excedem o total.")
        if len(self.note_results) != self.finalized_note_count:
            raise ValueError("note_results deve conter todas as notas finalizadas.")
        if self.official_score is not None and (
                self.kind is not SummaryKind.COMPLETE
                or self.finalized_note_count != self.total_note_count):
            raise ValueError("Score oficial só existe em resultado completo.")


@dataclass(frozen=True, slots=True)
class RequestRecord:
    id: str
    kind: RequestKind
    accepted: bool
    reason: Motivo | None = None


@dataclass(frozen=True, slots=True)
class RankingEntry:
    """Registro persistido de desempenho de um jogador."""

    player_name: str
    song_id: str
    song_title: str
    difficulty: str
    score: float
    accuracy_pct: float
    max_combo: int
    grade: str
    recorded_at: str

    def __post_init__(self) -> None:
        _texto(self.player_name, "player_name")
        _texto(self.song_id, "song_id")
        _texto(self.song_title, "song_title")
        _texto(self.difficulty, "difficulty")
        _faixa(self.score, "score", 0.0, 1000.0)
        _faixa(self.accuracy_pct, "accuracy_pct", 0.0, 100.0)
        _inteiro(self.max_combo, "max_combo")
        _texto(self.grade, "grade")
        _texto(self.recorded_at, "recorded_at")


@dataclass(frozen=True, slots=True)
class MusicalSnapshot:
    """Campos musicais de `GameState` calculados pelo motor de avaliação."""

    expected_note_index: int | None = None
    expected_midi_note: int | None = None
    sung_midi: float | None = None
    nearest_midi_note: int | None = None
    absolute_error_cents: float | None = None
    error_cents: float | None = None
    score: float | None = 0.0
    accuracy_pct: float | None = None
    combo: int = 0
    max_combo: int = 0
    feedback: Category | None = None
    feedback_note_index: int | None = None
    note_results: tuple[NoteResult, ...] = ()
    progress_s: float | None = None


@dataclass(frozen=True, slots=True)
class GameState:
    """Projeção imutável do estado da sessão publicada para a interface."""

    revision: int = 0
    phase: Phase = Phase.IDLE
    session_id: str | None = None
    song_id: str | None = None
    song_title: str | None = None
    song_duration_s: float | None = None
    song_time_s: float | None = None
    observation_time_s: float | None = None
    reference_notes: tuple[ReferenceNote, ...] = ()
    expected_note_index: int | None = None
    expected_midi_note: int | None = None
    sung_midi: float | None = None
    nearest_midi_note: int | None = None
    f0_hz: float | None = None
    display_f0_hz: float | None = None
    pitch_history: tuple[tuple[float, float | None], ...] = ()
    absolute_error_cents: float | None = None
    error_cents: float | None = None
    score: float | None = None
    accuracy_pct: float | None = None
    combo: int = 0
    max_combo: int = 0
    feedback: Category | None = None
    feedback_note_index: int | None = None
    note_results: tuple[NoteResult, ...] = ()
    technical_validity: TechnicalValidity = TechnicalValidity.NOT_STARTED
    technical_reason: Motivo | None = None
    last_request: RequestRecord | None = None
    final_result: FinalResult | None = None
    count_in_remaining_s: float | None = None
    published_monotonic_s: float | None = None
    clock_mode: str | None = None
    input_source: str | None = None
    lyrics: tuple[LyricPhrase, ...] = ()
    songs: tuple[str, ...] = ()
    song_ids: tuple[str, ...] = ()
    song_covers: tuple[str | None, ...] = ()
    song_keys: tuple[tuple[int, bool] | None, ...] = ()
    selected_song_index: int = 0
    key_shift: int = 0
    difficulty: str = "medio"
    perfect_cents: float = 45.0
    good_cents: float = 90.0
    player_name: str = "Jogador"
    ranking: tuple[RankingEntry, ...] = ()
    last_rank_position: int | None = None
    guide_enabled: bool = False
    latency_ms: int = 0
    calibration_status: str | None = None
