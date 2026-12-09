"""Executa o Karaoke PDS normalmente e grava telemetria real da audição para o relatório.

Não altera nenhum algoritmo do jogo: abre a mesma interface Pygame com microfone real,
mas registra fora do callback de áudio:
- audicao_real/microfone_bruto.wav : PCM bruto (16 kHz, mono, float32) da última partida;
- audicao_real/telemetria.json     : dispositivo PortAudio, latências, calibração, métricas
                                     de tempo real, PitchFrames e resultado final;
- audicao_real/tela_jogo_real.png  : captura automática de tela durante a partida (ou via F12).

Uso:
    python scripts/gravar_audicao.py
    python scripts/gravar_audicao.py --dificuldade medio --jogador "Seu Nome"
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pygame
import soundfile as sf

from main import _parse_dispositivo, construir_argparser
from src.audio_capture import BlocoAudio, CapturaAudio
from src.config import ASSETS, PADRAO, Config
from src.contracts import Phase, RequestKind
from src.midi_karaoke import SongEntry, carregar_entrada_musica, listar_musicas
from src.runtime import Runtime
from src.simulacao import CapturaSimulada, VozSintetica
from src.ui import InterfaceKaraoke


SAIDA_DIR = ROOT / "audicao_real"


class CapturaComGravacao(CapturaAudio):
    """CapturaAudio idêntica à produção, registrando blocos PCM na thread trabalhadora."""

    def __init__(self, *args, registro: dict, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._registro = registro
        self._pcm_blocos: list[np.ndarray] = []

    def iniciar(self, session_id: str | None = None):
        super().iniciar(session_id)
        self._pcm_blocos = []
        if not (session_id or "").startswith("calib-"):
            self._registro["stream_info"] = _sanitizar_json(self.informacoes_stream)
            self._registro["latencias_reportadas_s"] = list(self.latencias_reportadas_s)
            self._registro["modo_relogio"] = self.modo_relogio
            self._registro["captura_atual"] = self

    def obter_bloco(self, timeout=0.2) -> BlocoAudio:
        bloco = super().obter_bloco(timeout=timeout)
        if not (self.session_id or "").startswith("calib-"):
            self._pcm_blocos.append(bloco.pcm.copy())
        return bloco


class CapturaSimuladaComGravacao(CapturaSimulada):
    """Versão simulada para autoteste do script de telemetria."""

    def __init__(self, *args, registro: dict, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._registro = registro
        self._pcm_blocos: list[np.ndarray] = []

    def iniciar(self, session_id: str | None = None):
        super().iniciar(session_id)
        self._pcm_blocos = []
        if not (session_id or "").startswith("calib-"):
            self._registro["stream_info"] = _sanitizar_json(self.informacoes_stream)
            self._registro["latencias_reportadas_s"] = list(self.latencias_reportadas_s)
            self._registro["modo_relogio"] = self.modo_relogio
            self._registro["captura_atual"] = self

    def obter_bloco(self, timeout=0.2) -> BlocoAudio:
        bloco = super().obter_bloco(timeout=timeout)
        if not (self.session_id or "").startswith("calib-"):
            self._pcm_blocos.append(bloco.pcm.copy())
        return bloco


def _sanitizar_json(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_sanitizar_json(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitizar_json(v) for k, v in obj.items()}
    return str(obj)


class RuntimeComTelemetria(Runtime):
    """Intercepta apenas o início de sessão para registrar PitchFrames e resultados."""

    def __init__(self, *args, registro: dict, **kwargs) -> None:
        self._registro = registro
        super().__init__(*args, **kwargs)

    def _iniciar_sessao(self) -> None:
        self.metricas.limpar()
        self._registro["quadros"] = []
        self._registro["song_id"] = self.melodia.song_id
        self._registro["song_title"] = self.melodia.title
        self._registro["song_duration_s"] = self.melodia.duration_s
        self._registro["tuning_a4_hz"] = self.melodia.tuning_a4_hz
        self._registro["reference_notes"] = [asdict(n) for n in self.melodia.notes]
        self._registro["difficulty"] = self._dificuldade
        self._registro["key_shift"] = self._key_shift
        self._registro["delta_s"] = self._delta_s
        self._registro["calibration_status"] = self._calibration_status
        self._registro["player_name"] = self._player_name
        super()._iniciar_sessao()
        sessao = self._sessao
        if sessao is None:
            return
        # Atualiza metadados caso _iniciar_sessao tenha recarregado outra música
        self._registro["song_id"] = self.melodia.song_id
        self._registro["song_title"] = self.melodia.title
        self._registro["song_duration_s"] = self.melodia.duration_s
        self._registro["reference_notes"] = [asdict(n) for n in self.melodia.notes]
        self._registro["session_id"] = sessao.session_id

        motor = sessao.motor
        alimentar_orig = motor.alimentar

        def alimentar_gravando(quadro):
            alimentar_orig(quadro)
            snap = motor.consultar()
            self._registro["quadros"].append({
                "seq": quadro.sequence,
                "t": round(quadro.timestamp_s, 6),
                "f0": None if quadro.f0_hz is None else round(quadro.f0_hz, 4),
                "disp_f0": None if quadro.display_f0_hz is None else round(quadro.display_f0_hz, 4),
                "voiced": quadro.is_voiced,
                "conf": None if quadro.confidence is None else round(quadro.confidence, 4),
                "exp_midi": snap.expected_midi_note,
                "err_c": None if snap.error_cents is None else round(snap.error_cents, 3),
                "abs_c": None if snap.absolute_error_cents is None else round(snap.absolute_error_cents, 3),
            })

        motor.alimentar = alimentar_gravando


class InterfaceComCaptura(InterfaceKaraoke):
    """Salva captura de tela automática durante a partida (e sob demanda com F12)."""

    def __init__(self, *args, destino_print: Path, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._destino_print = destino_print
        self._print_sessao: str | None = None

    def desenhar(self, superficie: pygame.Surface, estado) -> None:
        super().desenhar(superficie, estado)
        if (estado.phase is Phase.RUNNING and estado.session_id is not None
                and estado.session_id != self._print_sessao
                and estado.song_time_s is not None and estado.song_duration_s
                and estado.song_time_s >= min(12.0, estado.song_duration_s * 0.35)
                and estado.display_f0_hz is not None and estado.expected_midi_note is not None):
            self._destino_print.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(superficie, str(self._destino_print))
            self._print_sessao = estado.session_id

    def processar_evento(self, evento, estado) -> bool:
        if evento.type == pygame.KEYDOWN and evento.key == pygame.K_F12 and self._tela is not None:
            self._destino_print.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(self._tela, str(self._destino_print))
            return True
        return super().processar_evento(evento, estado)


def salvar_telemetria(runtime: RuntimeComTelemetria, registro: dict, pasta: Path) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    estado = runtime.estado()
    captura = registro.pop("captura_atual", None)

    wav_info = None
    if captura is not None and getattr(captura, "_pcm_blocos", None):
        pcm = np.concatenate(captura._pcm_blocos).astype(np.float32)
        wav_path = pasta / "microfone_bruto.wav"
        sf.write(wav_path, pcm, captura.taxa, subtype="FLOAT")
        wav_info = {
            "arquivo": wav_path.name,
            "amostras": int(len(pcm)),
            "duracao_s": float(len(pcm) / captura.taxa),
            "taxa_hz": int(captura.taxa),
            "t_adc_base": captura.t_adc_base,
            "t_zero_dac": captura.t_zero_dac,
            "indice_inicio_reproducao": captura.indice_inicio_reproducao,
            "blocos_perdidos": int(captura.blocos_perdidos),
            "amostras_descartadas": int(captura.amostras_descartadas),
            "primeira_falha": captura.primeira_falha,
        }

    res = estado.final_result
    final_dict = None if res is None else {
        "kind": res.kind.value,
        "session_id": res.session_id,
        "policy_id": res.policy_id,
        "official_score": res.official_score,
        "partial_score": res.partial_score,
        "accuracy_pct": res.accuracy_pct,
        "max_combo": res.max_combo,
        "finalized_note_count": res.finalized_note_count,
        "total_note_count": res.total_note_count,
        "reason": asdict(res.reason) if res.reason else None,
        "note_results": [
            {
                "note_index": r.note_index,
                "category": r.category.value,
                "coverage_ratio": round(r.coverage_ratio, 4),
                "onset_error_s": None if r.onset_error_s is None else round(r.onset_error_s, 4),
            }
            for r in res.note_results
        ],
    }

    payload = {
        "gravado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase_final": estado.phase.value,
        "technical_validity": estado.technical_validity.value,
        "technical_reason": asdict(estado.technical_reason) if estado.technical_reason else None,
        "delta_s_final": runtime._delta_s,
        "calibration_status_final": runtime._calibration_status,
        "clock_mode_final": estado.clock_mode,
        "input_source": estado.input_source,
        "wav": wav_info,
        "metricas_runtime": runtime.metricas.resumo(),
        "final_result": final_dict,
        **registro,
    }
    json_path = pasta / "telemetria.json"
    json_path.write_text(json.dumps(_sanitizar_json(payload), indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"\n[OK] Telemetria real salva em: {json_path}")
    if wav_info:
        print(f"[OK] Áudio bruto salvo em:     {pasta / 'microfone_bruto.wav'} ({wav_info['duracao_s']:.2f} s)")
    if (pasta / "tela_jogo_real.png").is_file():
        print(f"[OK] Print do jogo salvo em:   {pasta / 'tela_jogo_real.png'}")


def main(argv: list[str] | None = None) -> int:
    args = construir_argparser().parse_args(argv)
    cfg: Config = PADRAO.com(
        melodia_path=args.melodia or PADRAO.melodia_path,
        acompanhamento_path=args.acompanhamento or PADRAO.acompanhamento_path,
        dispositivo=_parse_dispositivo(args.dispositivo),
        modo_relogio=args.relogio,
        dificuldade=args.dificuldade,
        player_name=args.jogador,
        delta_s=max(-200, min(500, int(args.latencia_ms))) / 1000.0,
        guide_enabled=bool(args.guia),
        ranking_path=args.ranking or PADRAO.ranking_path,
    )

    if args.melodia is not None:
        ext = args.melodia.suffix.lower()
        kind = "midi" if ext in (".mid", ".midi", ".kar") else "json"
        wav = args.acompanhamento
        if wav is None and kind == "json":
            par = args.melodia.with_suffix(".wav")
            wav = par if par.is_file() else cfg.acompanhamento_path
        elif wav is None and kind == "midi":
            par = args.melodia.with_suffix(".wav")
            wav = par if par.is_file() else None
        biblioteca = [SongEntry(args.melodia.stem, args.melodia.stem, args.melodia, kind, wav)]
    else:
        biblioteca = listar_musicas(ASSETS)
        if not biblioteca:
            biblioteca = [SongEntry("demo-pds-01", "Melodia de Demonstração PDS",
                                    cfg.melodia_path, "json", cfg.acompanhamento_path)]

    melodia, acompanhamento = carregar_entrada_musica(biblioteca[0], cfg)
    registro: dict = {"quadros": []}
    runtime_ref: list[RuntimeComTelemetria] = []

    if args.simular or args.sem_ui:
        tempo_real = not args.sem_ui

        def fabrica(c, pcm, modo):
            mel_atual = runtime_ref[0].melodia if runtime_ref else melodia
            voz = VozSintetica(mel_atual, desvio_cents=args.desvio_cents, taxa=c.taxa)
            return CapturaSimuladaComGravacao(
                pcm, voz=voz, tempo_real=tempo_real,
                taxa=c.taxa, bloco=c.bloco, capacidade_blocos=c.capacidade_blocos,
                tolerancia_relogio_s=c.tolerancia_relogio_s, modo_relogio=modo,
                registro=registro,
            )

        fonte = f"voz sintética ({args.desvio_cents:+.0f} cents)"
    else:
        def fabrica(c, pcm, modo):
            return CapturaComGravacao(
                pcm, c.taxa, c.bloco, c.capacidade_blocos,
                dispositivo=c.dispositivo,
                tolerancia_relogio_s=c.tolerancia_relogio_s,
                modo_relogio=modo, latencia=c.latencia_dispositivo,
                registro=registro,
            )

        fonte = "microfone"

    runtime = RuntimeComTelemetria(
        cfg, melodia, acompanhamento,
        fabrica_captura=fabrica, fonte_entrada=fonte,
        biblioteca=biblioteca, registro=registro,
    )
    runtime_ref.append(runtime)
    runtime.iniciar()
    try:
        if args.sem_ui:
            runtime.solicitar(RequestKind.START)
            runtime.aguardar(
                lambda e: e.phase in (Phase.FINISHED, Phase.CANCELLED, Phase.ERROR),
                timeout=max(10.0, melodia.duration_s + cfg.contagem_s + 10.0),
            )
            return 0

        ui = InterfaceComCaptura(
            obter_estado=runtime.estado,
            enviar_pedido=runtime.solicitar,
            tuning_a4_hz=cfg.tuning_a4_hz,
            midi_min=cfg.midi_min,
            midi_max=cfg.midi_max,
            salto_s=cfg.salto_s,
            titulo="Karaoke PDS (Gravando Audição)",
            destino_print=SAIDA_DIR / "tela_jogo_real.png",
        )
        ui.executar()
        return 0
    finally:
        salvar_telemetria(runtime, registro, SAIDA_DIR)
        runtime.encerrar(timeout=5.0)


if __name__ == "__main__":
    raise SystemExit(main())
