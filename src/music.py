"""Motor musical: carregamento de referência, conversões, avaliação, pontuação e combo.

Consome `PitchFrame` (`src.contracts`) em ordem e produz `MusicalSnapshot`,
`NoteResult` e `FinalResult`. Não acessa dispositivo de áudio, Pygame, YIN
ou relógio de parede: todos os tempos chegam já convertidos em segundos
musicais sem reaplicação de deslocamento.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
import json
import math
from numbers import Integral, Real
from pathlib import Path

from src.contracts import (Category, EvaluationPolicy, FinalResult, Melody, Motivo,
                           MusicalSnapshot, NoteResult, PitchFrame, ReferenceNote,
                           SummaryKind)


EPS = 1e-9  # Tolerância numérica (≪ 1 amostra, ≪ 1 cent); não amplia regras.
SCHEMA_VERSION = "0.1"
NOMES_NOTAS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
TOM_CIFRAS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
TOM_SOLFEJO = ("Dó", "Dó#", "Ré", "Mib", "Mi", "Fá", "Fá#", "Sol", "Láb", "Lá", "Sib", "Si")
_PERFIL_MAIOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_PERFIL_MENOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


# --------------------------------------------------------------------------
# Conversões musicais e tonalidade
# --------------------------------------------------------------------------

def hz_para_midi(f_hz: float, a4_hz: float = 440.0) -> float:
    """m = 69 + 12 log2(f / A4); MIDI contínuo."""
    if not math.isfinite(f_hz) or f_hz <= 0 or not math.isfinite(a4_hz) or a4_hz <= 0:
        raise ValueError("Frequências devem ser positivas e finitas.")
    return 69.0 + 12.0 * math.log2(f_hz / a4_hz)


def midi_para_hz(midi: float, a4_hz: float = 440.0) -> float:
    return a4_hz * 2.0 ** ((midi - 69.0) / 12.0)


def midi_mais_proximo(midi: float) -> int:
    """Arredondamento só para identificação; empate vai ao inteiro superior."""
    return int(math.floor(midi + 0.5))


def desvios_cents(sung_midi: float, ref_midi: float) -> tuple[float, float]:
    """(d_abs, d): d_abs = 100(m - r); d modular em [-600, 600)."""
    d_abs = 100.0 * (sung_midi - ref_midi)
    d = ((d_abs + 600.0) % 1200.0) - 600.0
    return d_abs, d


def classe_altura(midi: int) -> int:
    return midi % 12


def nome_nota(midi: int) -> str:
    return f"{NOMES_NOTAS[midi % 12]}{midi // 12 - 1}"


def estimar_tom_histograma(pesos_12: tuple[float, ...] | list[float]) -> tuple[int, bool]:
    """Estima `(tonica_pc, is_minor)` via correlação de Krumhansl-Schmuckler."""
    if len(pesos_12) != 12:
        raise ValueError("Histograma tonal deve ter 12 classes de altura.")
    vals = [float(x) for x in pesos_12]
    total = sum(vals)
    if total <= 0.0:
        return 0, False
    media_h = total / 12.0
    dh = [v - media_h for v in vals]
    norm_h = math.sqrt(sum(v * v for v in dh))
    if norm_h <= 1e-12:
        return 0, False

    melhor_corr = -1e9
    melhor = (0, False)
    for perfil, is_minor in ((_PERFIL_MAIOR, False), (_PERFIL_MENOR, True)):
        media_p = sum(perfil) / 12.0
        dp = [p - media_p for p in perfil]
        norm_p = math.sqrt(sum(v * v for v in dp))
        for tonica in range(12):
            num = sum(dh[(tonica + k) % 12] * dp[k] for k in range(12))
            corr = num / (norm_h * norm_p)
            if corr > melhor_corr:
                melhor_corr = corr
                melhor = (tonica, is_minor)
    return melhor


def estimar_tom_melodia(melodia: Melody) -> tuple[int, bool]:
    """Estima o tom original `(tonica_pc, is_minor)` de uma `Melody`."""
    hist = [0.0] * 12
    for nota in melodia.notes:
        hist[nota.midi_note % 12] += nota.duration_s
    return estimar_tom_histograma(hist)


def formatar_tom(tonic_pc: int | None, is_minor: bool = False, semitons: int = 0,
                 *, curto: bool = False) -> str:
    """Formata a tonalidade musical nominal resultante (ex.: `G (Sol)` ou `Em (Mi m)`)."""
    if tonic_pc is None:
        return "--"
    pc = (int(tonic_pc) + int(semitons)) % 12
    suf_c = "m" if is_minor else ""
    suf_s = " m" if is_minor else ""
    if curto:
        return f"{TOM_CIFRAS[pc]}{suf_c}"
    return f"{TOM_CIFRAS[pc]}{suf_c} ({TOM_SOLFEJO[pc]}{suf_s})"


def transpor_melodia(melodia: Melody, semitons: int, *, midi_min: int = 40, midi_max: int = 83) -> Melody:
    """Retorna nova `Melody` com as notas deslocadas em `semitons` dentro de `[midi_min, midi_max]`."""
    desloc = int(semitons)
    if desloc == 0:
        return melodia
    novas: list[ReferenceNote] = []
    for nota in melodia.notes:
        m = nota.midi_note + desloc
        while m < midi_min and m + 12 <= midi_max:
            m += 12
        while m > midi_max and m - 12 >= midi_min:
            m -= 12
        m = max(midi_min, min(midi_max, m))
        novas.append(ReferenceNote(nota.start_s, nota.end_s, m))
    return Melody(
        song_id=melodia.song_id,
        title=melodia.title,
        duration_s=melodia.duration_s,
        tuning_a4_hz=melodia.tuning_a4_hz,
        notes=tuple(novas),
        schema_version=melodia.schema_version,
        lyrics=melodia.lyrics,
    )


# --------------------------------------------------------------------------
# Carregamento e validação integral da melodia
# --------------------------------------------------------------------------

class MelodiaInvalida(ValueError):
    """Mapa rejeitado integralmente."""


_CAMPOS_RAIZ = {"schema_version", "song_id", "title", "duration_s", "tuning_a4_hz", "notes"}
_CAMPOS_NOTA = {"start_s", "end_s", "midi_note"}


def _numero(valor, nome: str) -> float:
    if isinstance(valor, bool) or not isinstance(valor, Real) or not math.isfinite(valor):
        raise MelodiaInvalida(f"{nome} deve ser número finito.")
    return float(valor)


def carregar_melodia(origem, *, tuning_a4_hz: float = 440.0, midi_min: int = 40,
                     midi_max: int = 83, primeira_nota_min_s: float = 0.25) -> Melody:
    """Carrega JSON (caminho, texto JSON ou mapeamento) e valida integralmente.

    Rejeita: campos ausentes/extras, tipos errados, notas fora de ordem ou
    sobrepostas, fora da duração ou da faixa operacional, afinação divergente
    da configuração, primeira nota antes de `primeira_nota_min_s` e notas
    contíguas da mesma classe de altura (repetição ambígua).
    """
    if isinstance(origem, Mapping):
        dados = origem
    else:
        try:
            if isinstance(origem, (str, Path)) and Path(origem).suffix.lower() == ".json":
                texto = Path(origem).read_text(encoding="utf-8")
            else:
                texto = str(origem)
            dados = json.loads(texto)
        except (OSError, json.JSONDecodeError) as exc:
            raise MelodiaInvalida(f"Não foi possível ler a melodia: {exc}") from exc
    if not isinstance(dados, Mapping):
        raise MelodiaInvalida("Raiz JSON deve ser um objeto.")
    chaves = set(dados)
    if chaves != _CAMPOS_RAIZ:
        raise MelodiaInvalida(f"Campos da raiz inválidos: faltando {sorted(_CAMPOS_RAIZ - chaves)}, "
                              f"extras {sorted(chaves - _CAMPOS_RAIZ)}.")
    if dados["schema_version"] != SCHEMA_VERSION:
        raise MelodiaInvalida(f"schema_version deve ser {SCHEMA_VERSION!r}.")
    for nome in ("song_id", "title"):
        if not isinstance(dados[nome], str) or not dados[nome].strip():
            raise MelodiaInvalida(f"{nome} deve ser texto não vazio.")
    duracao = _numero(dados["duration_s"], "duration_s")
    afinacao = _numero(dados["tuning_a4_hz"], "tuning_a4_hz")
    if duracao <= 0 or afinacao <= 0:
        raise MelodiaInvalida("duration_s e tuning_a4_hz devem ser positivos.")
    if abs(afinacao - tuning_a4_hz) > EPS:
        raise MelodiaInvalida("Afinação do mapa difere da configuração.")
    brutas = dados["notes"]
    if not isinstance(brutas, list) or not brutas:
        raise MelodiaInvalida("notes deve ser lista não vazia.")

    notas: list[ReferenceNote] = []
    for i, bruta in enumerate(brutas):
        if not isinstance(bruta, Mapping) or set(bruta) != _CAMPOS_NOTA:
            raise MelodiaInvalida(f"Nota {i}: exatamente start_s, end_s e midi_note.")
        inicio = _numero(bruta["start_s"], f"notes[{i}].start_s")
        fim = _numero(bruta["end_s"], f"notes[{i}].end_s")
        midi = bruta["midi_note"]
        if isinstance(midi, bool) or not isinstance(midi, Integral):
            raise MelodiaInvalida(f"Nota {i}: midi_note deve ser inteiro.")
        if not 0 <= midi <= 127 or not midi_min <= midi <= midi_max:
            raise MelodiaInvalida(f"Nota {i}: MIDI {midi} fora da faixa {midi_min}–{midi_max}.")
        if inicio < 0 or fim <= inicio or fim > duracao + EPS:
            raise MelodiaInvalida(f"Nota {i}: intervalo [{inicio}, {fim}) inválido.")
        if i == 0 and inicio + EPS < primeira_nota_min_s:
            raise MelodiaInvalida(f"Primeira nota deve iniciar em >= {primeira_nota_min_s} s.")
        if notas:
            anterior = notas[-1]
            if inicio + EPS < anterior.end_s:
                raise MelodiaInvalida(f"Nota {i} sobreposta ou fora de ordem.")
            if abs(inicio - anterior.end_s) <= EPS and classe_altura(midi) == classe_altura(anterior.midi_note):
                raise MelodiaInvalida(f"Nota {i}: repetição contígua da mesma classe é ambígua; "
                                      "use uma pausa ou una as notas.")
        notas.append(ReferenceNote(inicio, fim, int(midi)))
    return Melody(song_id=dados["song_id"], title=dados["title"], duration_s=duracao,
                  tuning_a4_hz=afinacao, notes=tuple(notas), schema_version=SCHEMA_VERSION)


def validar_duracao_pcm(melodia: Melody, quantidade_amostras: int, taxa: int) -> None:
    """Verifica se a duração do acompanhamento e do mapa coincidem até uma amostra."""
    if abs(quantidade_amostras / taxa - melodia.duration_s) > 1.0 / taxa + EPS:
        raise MelodiaInvalida(
            f"Acompanhamento ({quantidade_amostras / taxa:.4f} s) e mapa "
            f"({melodia.duration_s:.4f} s) têm durações diferentes.")


# --------------------------------------------------------------------------
# Avaliação de afinação, ritmo, pontuação e combo
# --------------------------------------------------------------------------

class _EstadoNota:
    __slots__ = ("tp", "tb", "onset_s", "first_aligned_s", "resultado")

    def __init__(self) -> None:
        self.tp = 0.0
        self.tb = 0.0
        self.onset_s: float | None = None
        self.first_aligned_s: float | None = None
        self.resultado: NoteResult | None = None


class MotorAvaliacao:
    """Motor de uma sessão; criar um novo objeto para cada tentativa.

    alimentar() recebe PitchFrames em ordem estrita. Consultas não pontuam.
    Cada observação representa a célula [t - H/2F_s, t + H/2F_s); células não
    se sobrepõem, então a cobertura nunca conta a janela de 64 ms inteira.
    """

    def __init__(self, melodia: Melody, session_id: str,
                 politica: EvaluationPolicy | None = None, *,
                 salto_s: float = 256 / 16_000) -> None:
        if not isinstance(melodia, Melody):
            raise TypeError("melodia deve ser Melody validada.")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id deve ser texto não vazio.")
        if not math.isfinite(salto_s) or salto_s <= 0:
            raise ValueError("salto_s deve ser positivo.")
        self.melodia = melodia
        self.session_id = session_id
        self.politica = politica or EvaluationPolicy()
        self._a4 = melodia.tuning_a4_hz
        self._salto = float(salto_s)
        self._meia = self._salto / 2
        self._notas = melodia.notes
        self._inicios = [n.start_s for n in self._notas]
        self._janelas_cobertura = self._calcular_janelas_cobertura(melodia, self.politica.grace_margin_s)
        self._duracao_total = sum(n.duration_s for n in self._notas)
        self._estados = [_EstadoNota() for _ in self._notas]
        self._ptr_cobertura = 0
        self._proxima = 0
        self._ultima_sequencia: int | None = None
        self._ultimo_ts: float | None = None
        self._progresso: float | None = None
        self._combo = 0
        self._max_combo = 0
        self._resultados: tuple[NoteResult, ...] = ()
        self._soma_ponderada = 0.0
        self._soma_acertos = 0.0
        self._duracao_finalizada = 0.0
        self._classe_estavel: int | None = None
        self._corrida: list[tuple[float, float, int]] = []
        self._ultimo_midi: float | None = None
        self._final: FinalResult | None = None
        self._snapshot: MusicalSnapshot | None = None

    # ---------------------------------------------------------------- estado
    @property
    def progresso_s(self) -> float | None:
        """M: fim da última célula contínua processada."""
        return self._progresso

    @property
    def todas_finalizadas(self) -> bool:
        return self._proxima == len(self._notas)

    @property
    def finalizadas(self) -> int:
        return self._proxima

    @property
    def resultado_final(self) -> FinalResult | None:
        return self._final

    @property
    def score(self) -> float:
        if self._duracao_total <= 0:
            return 0.0
        valor = self.politica.max_score * self._soma_ponderada / self._duracao_total
        return min(max(valor, 0.0), self.politica.max_score)

    @property
    def accuracy_pct(self) -> float | None:
        if self._duracao_finalizada <= 0:
            return None
        return min(max(100.0 * self._soma_acertos / self._duracao_finalizada, 0.0), 100.0)

    # ------------------------------------------------------------ alimentação
    def alimentar(self, quadro: PitchFrame) -> None:
        if self._final is not None:
            raise RuntimeError("Sessão de avaliação já finalizada.")
        if not isinstance(quadro, PitchFrame):
            raise TypeError("B consome somente PitchFrame.")
        if quadro.session_id != self.session_id:
            raise ValueError("PitchFrame de outra sessão.")
        esperado = 0 if self._ultima_sequencia is None else self._ultima_sequencia + 1
        if quadro.sequence != esperado:
            raise ValueError(f"Sequência {quadro.sequence} recebida; esperada {esperado}.")
        if self._ultimo_ts is not None and quadro.timestamp_s <= self._ultimo_ts:
            raise ValueError("timestamp_s regrediu ou duplicou.")
        if quadro.continuity != "continuous":
            raise ValueError("Observação sem continuidade não pode ser avaliada.")
        self._ultima_sequencia = quadro.sequence
        self._ultimo_ts = quadro.timestamp_s
        midi = hz_para_midi(quadro.f0_hz, self._a4) if quadro.is_voiced else None
        self._ultimo_midi = midi
        self._acumular_cobertura(quadro.timestamp_s, midi)
        self._detectar_entrada(quadro.timestamp_s, midi)
        self._progresso = quadro.timestamp_s + self._meia
        self._finalizar_elegiveis()
        self._snapshot = None

    @staticmethod
    def _calcular_janelas_cobertura(melodia: Melody, grace_s: float) -> tuple[tuple[float, float], ...]:
        """Janelas de cobertura por nota; sem sobreposição e idênticas a [start, end] quando grace=0."""
        notas = melodia.notes
        if grace_s <= 0.0:
            return tuple((n.start_s, n.end_s) for n in notas)
        janelas: list[tuple[float, float]] = []
        for i, n in enumerate(notas):
            prev_end = notas[i - 1].end_s if i > 0 else 0.0
            next_start = notas[i + 1].start_s if i + 1 < len(notas) else melodia.duration_s
            pre = min(grace_s * 0.35, max(0.0, (n.start_s - prev_end) * 0.30))
            post = min(grace_s, max(0.0, (next_start - n.end_s) * 0.65))
            janelas.append((max(0.0, n.start_s - pre), min(melodia.duration_s, n.end_s + post)))
        return tuple(janelas)

    def _acumular_cobertura(self, ts: float, midi: float | None) -> None:
        inicio = max(ts - self._meia, 0.0)
        fim = min(ts + self._meia, self.melodia.duration_s)
        if fim <= inicio:
            return
        notas = self._notas
        janelas = self._janelas_cobertura
        i = self._ptr_cobertura
        while i < len(notas) and janelas[i][1] <= inicio:
            i += 1
        self._ptr_cobertura = i
        if midi is None:
            return  # Silêncio/baixa periodicidade: ausência de acerto.
        pol = self.politica
        j = i
        while j < len(notas) and janelas[j][0] < fim:
            nota, estado = notas[j], self._estados[j]
            es, ee = janelas[j]
            sobreposicao = min(fim, ee) - max(inicio, es)
            if sobreposicao > 0 and estado.resultado is None:
                erro = abs(desvios_cents(midi, nota.midi_note)[1])
                if erro <= pol.perfect_cents + EPS:
                    estado.tp += sobreposicao
                elif erro <= pol.good_cents + EPS:
                    estado.tb += sobreposicao
                if erro <= pol.onset_cents + EPS and estado.first_aligned_s is None:
                    estado.first_aligned_s = max(inicio, nota.start_s)
            j += 1

    def _detectar_entrada(self, ts: float, midi: float | None) -> None:
        if midi is None:
            self._classe_estavel = None  # Ausência de voz permite nova entrada.
            self._corrida = []
            return
        classe = classe_altura(midi_mais_proximo(midi))
        if classe == self._classe_estavel:
            # Em canto ligado (legato), permite entrada em nova nota que já iniciou e bate na altura.
            self._associar_legato(ts, midi)
            self._corrida = []
            return
        if self._corrida and abs(desvios_cents(midi, self._corrida[-1][1])[1]) > 95.0:
            self._corrida = []
        self._corrida.append((ts, midi, classe))
        if len(self._corrida) >= self.politica.onset_frames:
            self._associar(self._corrida)
            self._classe_estavel = classe
            self._corrida = []

    def _associar_legato(self, ts: float, midi: float) -> None:
        """Registra entrada quando o cantor sustenta a mesma altura entrando em nova nota ligada."""
        pol = self.politica
        janela = pol.onset_window_s
        k = max(bisect_right(self._inicios, ts - janela - EPS) - 1, 0)
        while k < len(self._notas) and self._inicios[k] <= ts + EPS:
            nota, estado = self._notas[k], self._estados[k]
            if (estado.onset_s is None and estado.resultado is None
                    and ts + EPS >= nota.start_s
                    and nota.start_s - janela <= ts <= nota.end_s + EPS
                    and abs(desvios_cents(midi, nota.midi_note)[1]) <= pol.onset_cents + EPS):
                estado.onset_s = max(nota.start_s, min(ts, nota.end_s))
                return
            k += 1

    def _associar(self, corrida: list[tuple[float, float, int]]) -> None:
        pol = self.politica
        t0 = corrida[0][0]
        janela = pol.onset_window_s
        k = max(bisect_right(self._inicios, t0 - janela - EPS) - 1, 0)
        melhor, melhor_dist = None, math.inf
        while k < len(self._notas) and self._inicios[k] <= t0 + janela + EPS:
            nota, estado = self._notas[k], self._estados[k]
            dist = abs(nota.start_s - t0)
            if (estado.onset_s is None and estado.resultado is None and dist <= janela + EPS
                    and all(abs(desvios_cents(m, nota.midi_note)[1]) <= pol.onset_cents + EPS
                            for _, m, _ in corrida)
                    and dist < melhor_dist - EPS):
                melhor, melhor_dist = k, dist  # Empate mantém a nota anterior.
            k += 1
        if melhor is not None:
            self._estados[melhor].onset_s = t0

    def _finalizar_elegiveis(self) -> None:
        pol = self.politica
        while self._proxima < len(self._notas):
            nota = self._notas[self._proxima]
            _, ee = self._janelas_cobertura[self._proxima]
            limite = max(ee, nota.start_s + pol.onset_window_s + 2 * self._salto)
            if self._progresso + EPS < limite:
                return
            if self._corrida and abs(self._corrida[0][0] - nota.start_s) <= pol.onset_window_s + EPS:
                return  # Candidato elegível ainda não resolvido.
            self._finalizar_nota(self._proxima)
            self._proxima += 1

    def _finalizar_nota(self, indice: int) -> None:
        pol, nota, estado = self.politica, self._notas[indice], self._estados[indice]
        duracao = nota.duration_s
        tp = min(max(estado.tp, 0.0), duracao)
        tb = min(max(estado.tb, 0.0), duracao - tp)
        cobertura = min((tp + tb) / duracao, 1.0)
        perfeita = tp / duracao
        onset = estado.onset_s
        if onset is None and estado.first_aligned_s is not None and cobertura >= pol.good_coverage - EPS:
            onset = estado.first_aligned_s
        elif (pol.grace_margin_s > 0.0 and onset is not None and estado.first_aligned_s is not None
              and cobertura >= pol.good_coverage - EPS
              and abs(estado.first_aligned_s - nota.start_s) < abs(onset - nota.start_s)):
            onset = estado.first_aligned_s
        erro = None if onset is None else onset - nota.start_s
        if (cobertura >= pol.perfect_coverage - EPS and perfeita >= pol.perfect_ratio - EPS
                and erro is not None and abs(erro) <= pol.perfect_onset_s + EPS):
            categoria, peso = Category.PERFEITO, pol.perfect_weight
        elif (cobertura >= pol.good_coverage - EPS and erro is not None
              and abs(erro) <= pol.good_onset_s + EPS):
            categoria, peso = Category.BOM, pol.good_weight
        else:
            categoria, peso = Category.ERROU, pol.miss_weight
        self._combo = self._combo + 1 if categoria is not Category.ERROU else 0
        self._max_combo = max(self._max_combo, self._combo)
        resultado = NoteResult(
            note_index=indice, category=categoria, policy_id=pol.policy_id,
            category_weight=peso, combo_after=self._combo, expected_duration_s=duracao,
            perfect_duration_s=tp, good_duration_s=tb, coverage_ratio=cobertura,
            onset_s=onset, onset_error_s=erro)
        estado.resultado = resultado
        self._resultados = self._resultados + (resultado,)
        self._soma_ponderada += duracao * peso
        self._soma_acertos += tp + tb
        self._duracao_finalizada += duracao

    # ---------------------------------------------------------------- consulta
    def nota_em(self, t: float | None) -> int | None:
        if t is None:
            return None
        k = bisect_right(self._inicios, t) - 1
        if k >= 0 and self._notas[k].start_s <= t < self._notas[k].end_s:
            return k
        return None

    def consultar(self) -> MusicalSnapshot:
        """Campos musicais de GameState; não altera pontuação."""
        if self._snapshot is not None:
            return self._snapshot
        esperado = self.nota_em(self._ultimo_ts)
        midi_esperado = None if esperado is None else self._notas[esperado].midi_note
        cantado = self._ultimo_midi
        proximo = None if cantado is None else midi_mais_proximo(cantado)
        d_abs = d = None
        if cantado is not None and midi_esperado is not None:
            d_abs, d = desvios_cents(cantado, midi_esperado)
        ultimo = self._resultados[-1] if self._resultados else None
        invalido = self._final is not None and self._final.kind is SummaryKind.INVALID
        self._snapshot = MusicalSnapshot(
            expected_note_index=esperado, expected_midi_note=midi_esperado,
            sung_midi=cantado, nearest_midi_note=proximo,
            absolute_error_cents=d_abs, error_cents=d,
            score=None if invalido else self.score,
            accuracy_pct=None if invalido else self.accuracy_pct,
            combo=self._combo, max_combo=self._max_combo,
            feedback=None if ultimo is None else ultimo.category,
            feedback_note_index=None if ultimo is None else ultimo.note_index,
            note_results=self._resultados, progress_s=self._progresso)
        return self._snapshot

    # ------------------------------------------------------------ finalização
    def _resumo(self, kind: SummaryKind, motivo: Motivo | None) -> FinalResult:
        completo = kind is SummaryKind.COMPLETE
        invalido = kind is SummaryKind.INVALID
        self._final = FinalResult(
            kind=kind, session_id=self.session_id, policy_id=self.politica.policy_id,
            official_score=self.score if completo else None,
            partial_score=None if (completo or invalido) else self.score,
            accuracy_pct=None if invalido else self.accuracy_pct,
            max_combo=self._max_combo, reason=motivo,
            finalized_note_count=self._proxima, total_note_count=len(self._notas),
            note_results=self._resultados)
        self._snapshot = None
        return self._final

    def concluir(self) -> FinalResult:
        """Resumo completo; exige todas as notas finalizadas. Idempotente."""
        if self._final is not None:
            return self._final
        if not self.todas_finalizadas:
            raise RuntimeError("Ainda há notas sem condição de finalização.")
        return self._resumo(SummaryKind.COMPLETE, None)

    def cancelar(self, motivo: Motivo | None = None) -> FinalResult:
        """Resumo parcial: futuras não viram Errou; sem score oficial."""
        if self._final is not None:
            return self._final
        return self._resumo(SummaryKind.PARTIAL,
                            motivo or Motivo("cancelado", "Partida cancelada pelo usuário."))

    def invalidar(self, motivo: Motivo) -> FinalResult:
        """Falha técnica: sem score; não converte falha em erro do cantor."""
        if self._final is not None:
            return self._final
        return self._resumo(SummaryKind.INVALID, motivo)
