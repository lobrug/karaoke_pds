"""Medição sintética: python -m tests.benchmark_pitch. Não abre hardware.

Não mede espera em fila, apresentação visual ou latência física. Sem limite
de tempo como asserção: resultados são específicos desta máquina/execução.
"""

import json
import platform
from time import perf_counter_ns

import numpy as np
import scipy

from src.pitch import EstimadorYIN, PublicadorPitchFrame
from tests.audio_fixtures import bloco, janela, seno


def medir(operacao, repeticoes=1000, aquecimento=100):
    for _ in range(aquecimento):
        operacao()
    tempos = np.empty(repeticoes)
    for i in range(repeticoes):
        inicio = perf_counter_ns()
        operacao()
        tempos[i] = (perf_counter_ns() - inicio) / 1e6
    return dict(repeticoes=repeticoes, aquecimento=aquecimento,
                mediana_ms=float(np.median(tempos)), p95_ms=float(np.percentile(tempos, 95)),
                p99_ms=float(np.percentile(tempos, 99)), maximo_ms=float(np.max(tempos)),
                acima_de_16_ms=int(np.count_nonzero(tempos > 16)))


def main():
    estimador = EstimadorYIN()
    sinais = dict(seno220=seno(), silencio=np.zeros(1024, np.float32),
                  ruido=np.random.default_rng(42).normal(0, 0.2, 1024).astype(np.float32))
    resultado = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                     plataforma=platform.platform(), salto_ms=16, janela_ms=64, yin={})
    for nome, pcm in sinais.items():
        atual = janela(pcm)
        resultado["yin"][nome] = medir(lambda: estimador.processar_janela(atual))
    publicador = PublicadorPitchFrame()
    publicador.definir_ancoras(session_id="sessao", stream_id="stream", t_adc_base=10, t_zero_dac=10)
    sinal = seno(220, 256 * 1104)
    posicao = 0

    def processar_salto():
        nonlocal posicao
        atual = bloco(sinal[posicao*256:(posicao+1)*256], posicao*256, posicao)
        publicador.processar_bloco(atual)
        posicao += 1

    resultado["a2_a4_por_bloco"] = medir(processar_salto)
    print(json.dumps(resultado, indent=2))


if __name__ == "__main__":
    main()
