"""Testes B1–B6: carregamento de melodia, conversões, cobertura, entradas, score e combo."""

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import unittest

from src.contracts import Category, EvaluationPolicy, Motivo, PitchFrame, SummaryKind
from src.music import (MelodiaInvalida, MotorAvaliacao, carregar_melodia,
                       desvios_cents, hz_para_midi, midi_mais_proximo,
                       midi_para_hz, nome_nota, validar_duracao_pcm)


SALTO_S = 256 / 16_000


def _melodia_dict(**overrides):
    base = {
        "schema_version": "0.1",
        "song_id": "teste-01",
        "title": "Teste",
        "duration_s": 4.0,
        "tuning_a4_hz": 440.0,
        "notes": [
            {"start_s": 0.5, "end_s": 1.5, "midi_note": 60},
            {"start_s": 2.0, "end_s": 3.0, "midi_note": 64},
        ],
    }
    base.update(overrides)
    return base


def _frame(seq: int, ts: float, f0: float | None, *, sid: str = "s1",
           continuity: str = "continuous") -> PitchFrame:
    return PitchFrame(
        session_id=sid,
        sequence=seq,
        timestamp_s=ts,
        f0_hz=f0,
        is_voiced=f0 is not None,
        confidence=0.98 if f0 is not None else 0.0,
        continuity=continuity,
        display_f0_hz=f0,
    )


def _alimentar_intervalo(motor: MotorAvaliacao, t_ini: float, t_fim: float,
                         fn_f0, *, seq_ini: int = 0, sid: str = "s1") -> int:
    seq = seq_ini
    n = int(round((t_fim - t_ini) / SALTO_S))
    for k in range(n):
        ts = t_ini + k * SALTO_S
        motor.alimentar(_frame(seq, ts, fn_f0(ts), sid=sid))
        seq += 1
    return seq


class ConversoesTests(unittest.TestCase):
    def test_hz_midi_e_arredondamento(self):
        self.assertAlmostEqual(hz_para_midi(440.0), 69.0)
        self.assertAlmostEqual(hz_para_midi(261.6255653005986), 60.0, places=6)
        self.assertAlmostEqual(midi_para_hz(69.0), 440.0)
        self.assertEqual(midi_mais_proximo(60.5), 61)  # Empate ao inteiro superior.
        self.assertEqual(midi_mais_proximo(60.499), 60)
        self.assertEqual(nome_nota(60), "C4")
        self.assertEqual(nome_nota(69), "A4")

    def test_desvios_cents_absoluto_e_modular(self):
        d_abs, d_mod = desvios_cents(72.0, 60.0)
        self.assertAlmostEqual(d_abs, 1200.0)
        self.assertAlmostEqual(d_mod, 0.0)
        d_abs2, d_mod2 = desvios_cents(60.25, 60.0)
        self.assertAlmostEqual(d_abs2, 25.0)
        self.assertAlmostEqual(d_mod2, 25.0)
        d_abs3, d_mod3 = desvios_cents(71.5, 60.0)
        self.assertAlmostEqual(d_abs3, 1150.0)
        self.assertAlmostEqual(d_mod3, -50.0)


class MelodiaTests(unittest.TestCase):
    def test_carrega_assets_melody(self):
        m = carregar_melodia(Path("assets/melody.json"))
        self.assertEqual(m.song_id, "demo-pds-01")
        self.assertGreater(len(m.notes), 0)
        validar_duracao_pcm(m, int(round(m.duration_s * 16_000)), 16_000)

    def test_rejeita_mapas_invalidos(self):
        invalidos = [
            _melodia_dict(schema_version="0.2"),
            _melodia_dict(tuning_a4_hz=442.0),
            _melodia_dict(notes=[]),
            _melodia_dict(notes=[{"start_s": 0.1, "end_s": 0.5, "midi_note": 60}]),
            _melodia_dict(notes=[{"start_s": 0.5, "end_s": 1.0, "midi_note": 39}]),
            _melodia_dict(notes=[
                {"start_s": 0.5, "end_s": 1.0, "midi_note": 60},
                {"start_s": 0.9, "end_s": 1.5, "midi_note": 62},
            ]),
            _melodia_dict(notes=[
                {"start_s": 0.5, "end_s": 1.0, "midi_note": 60},
                {"start_s": 1.0, "end_s": 1.5, "midi_note": 72},  # Mesma classe contígua.
            ]),
            _melodia_dict(notes=[{"start_s": 0.5, "end_s": 4.5, "midi_note": 60}]),
        ]
        for caso in invalidos:
            with self.subTest(caso=caso), self.assertRaises(MelodiaInvalida):
                carregar_melodia(caso)


class MotorAvaliacaoTests(unittest.TestCase):
    def test_nota_perfeita_bom_errou_e_combo(self):
        m = carregar_melodia(_melodia_dict(duration_s=5.5, notes=[
            {"start_s": 0.5, "end_s": 1.5, "midi_note": 60},
            {"start_s": 2.0, "end_s": 3.0, "midi_note": 64},
            {"start_s": 3.5, "end_s": 4.5, "midi_note": 67},
        ]))
        motor = MotorAvaliacao(m, "s1")

        def f0_em(t: float) -> float | None:
            if 0.5 <= t < 1.5:
                return midi_para_hz(60.0)          # Perfeito (0 cents, onset 0 ms).
            if 2.0 <= t < 3.0:
                return midi_para_hz(64.35)         # Bom (+35 cents, onset 0 ms).
            if 3.5 <= t < 4.5:
                return midi_para_hz(67.80)         # Errou (+80 cents).
            return None

        _alimentar_intervalo(motor, 0.0, 5.2, f0_em)
        snap_antes = motor.consultar()
        self.assertEqual(motor.consultar(), snap_antes)  # Consulta não altera estado.
        res = motor.concluir()
        self.assertIs(motor.concluir(), res)  # Idempotente.
        self.assertEqual(res.kind, SummaryKind.COMPLETE)
        self.assertEqual([r.category for r in res.note_results],
                         [Category.PERFEITO, Category.BOM, Category.ERROU])
        self.assertAlmostEqual(res.official_score, 1000.0 * (1.0 + 0.6 + 0.0) / 3.0, places=3)
        self.assertEqual(res.max_combo, 2)
        self.assertEqual(res.note_results[2].combo_after, 0)
        with self.assertRaises(FrozenInstanceError):
            res.max_combo = 99

    def test_limites_inclusivos_cobertura_oitava_e_atraso(self):
        m = carregar_melodia(_melodia_dict(duration_s=3.5, notes=[
            {"start_s": 0.5, "end_s": 1.5, "midi_note": 60},
            {"start_s": 2.0, "end_s": 3.0, "midi_note": 62},
        ]))
        motor = MotorAvaliacao(m, "s1")

        def f0_em(t: float) -> float | None:
            if 0.57 <= t < 1.5:
                return midi_para_hz(72.0)  # Uma oitava acima (+1200 cents -> d=0), atraso ~70 ms.
            if 2.13 <= t < 2.85:
                return midi_para_hz(62.20)  # Atraso ~130 ms (> 80 ms, <= 150 ms) -> Bom.
            return None

        _alimentar_intervalo(motor, 0.0, 3.4, f0_em)
        res = motor.concluir()
        self.assertEqual(res.note_results[0].category, Category.PERFEITO)
        self.assertEqual(res.note_results[1].category, Category.BOM)

    def test_nota_curta_aguarda_janela_de_entrada(self):
        m = carregar_melodia(_melodia_dict(duration_s=1.5, notes=[
            {"start_s": 0.5, "end_s": 0.6, "midi_note": 60},
        ]))
        motor = MotorAvaliacao(m, "s1")
        seq = _alimentar_intervalo(motor, 0.0, 0.61, lambda t: midi_para_hz(60.0) if t >= 0.56 else None)
        self.assertEqual(motor.finalizadas, 0)  # Ainda dentro da janela de 150 ms + 2H/Fs.
        _alimentar_intervalo(motor, 0.61, 0.85, lambda t: midi_para_hz(60.0), seq_ini=seq)
        self.assertEqual(motor.finalizadas, 1)
        self.assertIsNotNone(motor.concluir().note_results[0].onset_s)

    def test_legato_em_notas_repetidas_nao_marca_errou(self):
        m = carregar_melodia(_melodia_dict(duration_s=3.5, notes=[
            {"start_s": 0.4, "end_s": 0.8, "midi_note": 65},
            {"start_s": 0.9, "end_s": 1.3, "midi_note": 65},
            {"start_s": 1.4, "end_s": 1.8, "midi_note": 65},
        ]))
        motor = MotorAvaliacao(m, "s1")
        _alimentar_intervalo(motor, 0.0, 2.2,
                            lambda t: midi_para_hz(65.0) if 0.38 <= t <= 1.85 else None)
        res = motor.concluir()
        self.assertEqual([r.category for r in res.note_results],
                         [Category.PERFEITO, Category.PERFEITO, Category.PERFEITO])
        self.assertGreater(res.official_score, 980.0)

    def test_margem_de_graca_em_notas_curtas_no_medio_sem_afetar_dificil(self):
        from src.config import POLITICAS_DIFICULDADE
        m = carregar_melodia(_melodia_dict(duration_s=2.0, notes=[
            {"start_s": 0.50, "end_s": 0.62, "midi_note": 60},  # Nota curta (120 ms) com pausa depois
            {"start_s": 0.90, "end_s": 1.40, "midi_note": 64},
        ]))
        # Cantor entra com atraso tipico de 85 ms + 80 cents de desvio (perto do tom).
        def f0_em(t: float) -> float | None:
            if 0.585 <= t < 0.72:
                return midi_para_hz(60.80)
            if 0.985 <= t < 1.45:
                return midi_para_hz(64.80)
            return None

        motor_medio = MotorAvaliacao(m, "s-med", POLITICAS_DIFICULDADE["medio"])
        _alimentar_intervalo(motor_medio, 0.0, 1.9, f0_em, sid="s-med")
        res_med = motor_medio.concluir()
        self.assertEqual([r.category for r in res_med.note_results], [Category.BOM, Category.BOM])

        motor_dif = MotorAvaliacao(m, "s-dif", POLITICAS_DIFICULDADE["dificil"])
        _alimentar_intervalo(motor_dif, 0.0, 1.9, f0_em, sid="s-dif")
        res_dif = motor_dif.concluir()
        self.assertEqual([r.category for r in res_dif.note_results], [Category.ERROU, Category.ERROU])

    def test_cancelamento_e_invalidacao_nao_fabricam_notas_futuras(self):
        m = carregar_melodia(_melodia_dict())
        motor_c = MotorAvaliacao(m, "s1")
        _alimentar_intervalo(motor_c, 0.0, 1.8, lambda t: midi_para_hz(60.0) if 0.5 <= t < 1.5 else None)
        parcial = motor_c.cancelar()
        self.assertEqual(parcial.kind, SummaryKind.PARTIAL)
        self.assertIsNone(parcial.official_score)
        self.assertIsNotNone(parcial.partial_score)
        self.assertEqual(parcial.finalized_note_count, 1)
        self.assertEqual(parcial.total_note_count, 2)

        motor_i = MotorAvaliacao(m, "s1")
        inv = motor_i.invalidar(Motivo("falha_audio", "overflow"))
        self.assertEqual(inv.kind, SummaryKind.INVALID)
        self.assertIsNone(inv.official_score)
        self.assertIsNone(inv.partial_score)
        self.assertIsNone(motor_i.consultar().score)

    def test_sequencia_descontinua_rejeitada(self):
        m = carregar_melodia(_melodia_dict())
        motor = MotorAvaliacao(m, "s1")
        motor.alimentar(_frame(0, 0.0, None))
        with self.assertRaises(ValueError):
            motor.alimentar(_frame(2, 0.032, None))
        with self.assertRaises(ValueError):
            motor.alimentar(_frame(1, 0.016, None, continuity="broken"))


if __name__ == "__main__":
    unittest.main()
