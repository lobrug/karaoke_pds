"""Ponto de entrada principal do Karaoke PDS.

Conecta configuração, carregamento de melodia/acompanhamento (JSON ou MIDI/KAR),
orquestração (`Runtime`) e interface Pygame (`InterfaceKaraoke`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from src.config import ASSETS, DIFICULDADES, PADRAO, Config
from src.contracts import Phase, RequestKind
from src.midi_karaoke import SongEntry, carregar_entrada_musica, listar_musicas
from src.runtime import Runtime
from src.simulacao import CapturaSimulada, VozSintetica
from src.ui import InterfaceKaraoke


def construir_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Karaoke PDS — Avaliação de afinação em tempo real")
    p.add_argument("--melodia", type=Path, default=None,
                   help="Caminho JSON ou .mid/.kar da música (padrão: catálogo em assets/).")
    p.add_argument("--acompanhamento", type=Path, default=None,
                   help="Caminho WAV mono de acompanhamento (opcional para MIDI).")
    p.add_argument("--dispositivo", type=str, default=None,
                   help="Índice ou nome do dispositivo de áudio (PortAudio).")
    p.add_argument("--relogio", choices=("auto", "hardware", "nominal"), default=PADRAO.modo_relogio,
                   help="Modo de relógio ADC/DAC.")
    p.add_argument("--dificuldade", choices=DIFICULDADES, default=PADRAO.dificuldade,
                   help="Nível de tolerância na avaliação (facil, medio, dificil).")
    p.add_argument("--jogador", type=str, default=PADRAO.player_name,
                   help="Nome do jogador para o ranking.")
    p.add_argument("--ranking", type=Path, default=None,
                   help="Caminho JSON para persistência do ranking de jogadores.")
    p.add_argument("--latencia-ms", type=int, default=0,
                   help="Compensação de latência do microfone em ms (-200 a +500).")
    p.add_argument("--guia", action="store_true",
                   help="Toca a melodia vocal suavemente junto com a banda (use fones).")
    p.add_argument("--simular", action="store_true",
                   help="Executa com entrada sintética em vez de microfone.")
    p.add_argument("--desvio-cents", type=float, default=0.0,
                   help="Desvio em cents da voz sintética no modo --simular.")
    p.add_argument("--sem-ui", action="store_true",
                   help="Executa uma partida simulada/headless e imprime o resumo JSON.")
    p.add_argument("--listar-dispositivos", action="store_true",
                   help="Lista dispositivos PortAudio disponíveis e sai.")
    return p


def _parse_dispositivo(valor: str | None):
    if valor is None:
        return None
    try:
        return int(valor)
    except ValueError:
        return valor


def _resumo_para_dict(estado) -> dict:
    res = estado.final_result
    return {
        "song_id": estado.song_id,
        "song_title": estado.song_title,
        "phase": estado.phase.value,
        "technical_validity": estado.technical_validity.value,
        "technical_reason": asdict(estado.technical_reason) if estado.technical_reason else None,
        "final_result": None if res is None else {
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
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = construir_argparser().parse_args(argv)
    if args.listar_dispositivos:
        import sounddevice as sd
        print(sd.query_devices())
        return 0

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

    runtime_ref: list[Runtime] = []
    if args.simular or args.sem_ui:
        tempo_real = not args.sem_ui

        def fabrica(c, pcm, modo):
            mel_atual = runtime_ref[0].melodia if runtime_ref else melodia
            voz = VozSintetica(mel_atual, desvio_cents=args.desvio_cents, taxa=c.taxa)
            return CapturaSimulada(
                pcm, voz=voz, tempo_real=tempo_real,
                taxa=c.taxa, bloco=c.bloco, capacidade_blocos=c.capacidade_blocos,
                tolerancia_relogio_s=c.tolerancia_relogio_s, modo_relogio=modo)

        fonte = f"voz sintética ({args.desvio_cents:+.0f} cents)"
    else:
        fabrica = None
        fonte = "microfone"

    runtime = Runtime(cfg, melodia, acompanhamento, fabrica_captura=fabrica,
                      fonte_entrada=fonte, biblioteca=biblioteca)
    runtime_ref.append(runtime)
    runtime.iniciar()
    try:
        if args.sem_ui:
            runtime.solicitar(RequestKind.START)
            estado = runtime.aguardar(
                lambda e: e.phase in (Phase.FINISHED, Phase.CANCELLED, Phase.ERROR),
                timeout=max(10.0, melodia.duration_s + cfg.contagem_s + 10.0),
            )
            saida = _resumo_para_dict(estado)
            saida["metricas"] = runtime.metricas.resumo()
            print(json.dumps(saida, indent=2, ensure_ascii=False))
            return 0 if estado.phase is Phase.FINISHED else 1

        ui = InterfaceKaraoke(
            obter_estado=runtime.estado,
            enviar_pedido=runtime.solicitar,
            tuning_a4_hz=cfg.tuning_a4_hz,
            midi_min=cfg.midi_min,
            midi_max=cfg.midi_max,
            salto_s=cfg.salto_s,
            titulo="Karaoke PDS",
        )
        ui.executar()
        return 0
    finally:
        runtime.encerrar(timeout=5.0)


if __name__ == "__main__":
    sys.exit(main())
