# Karaoke PDS

Jogo desktop de karaokê com avaliação de afinação e ritmo em tempo real, desenvolvido para a disciplina de Processamento Digital de Sinais da UTFPR por Lorenzo Brugnolo Rosa, Luiz Bonfa dos Santos e João Francisco Barcala Paulo.

A fundamentação teórica, a arquitetura do sistema e os resultados experimentais encontram-se na documentação oficial do projeto, disponibilizada separadamente deste repositório.

## Pré-requisitos

- **Python**: versão `3.10` ou superior (validado em Python `3.14` no Windows 11).
- **Sistema operacional e áudio**: Windows 10/11 com subsistema de áudio ativo (compatível também com Linux e macOS desde que PortAudio e `libsndfile` estejam instalados no sistema).
- **Microfone**: necessário para jogar normalmente e gravar sessões reais (dispensável nos modos `--simular` e `--sem-ui`).
- **Fones de ouvido**: recomendados durante o uso com microfone (especialmente com a voz-guia ativada) para evitar que o acompanhamento vaze para a captura vocal.
- **Dependências Python**: instaladas via `requirements.txt` (`numpy`, `scipy`, `sounddevice`, `soundfile` e `pygame-ce`). Em distribuições Linux, instale também `libportaudio2` e `libsndfile1` pelo gerenciador de pacotes caso não estejam presentes.

## Como compilar e executar

O projeto é escrito em Python, que é uma linguagem interpretada: **não há etapa de compilação tradicional** (não é gerado executável). "Compilar" aqui significa preparar o ambiente (instalar o Python, as bibliotecas de sistema e as dependências) e, opcionalmente, pré-compilar os módulos para bytecode a fim de verificar se não há erros de sintaxe.

### Linux (Ubuntu/Debian, Fedora, Arch)

1. Instale o Python 3.10+, o `venv`, o Git e as bibliotecas de áudio do sistema (PortAudio e libsndfile):

```bash
# Ubuntu / Debian / Mint
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git libportaudio2 libsndfile1

# Fedora
sudo dnf install -y python3 python3-pip git portaudio libsndfile

# Arch / Manjaro
sudo pacman -S --needed python python-pip git portaudio libsndfile
```

2. Clone o repositório e acesse a pasta do projeto:

```bash
git clone https://github.com/lobrug/karaoke_pds.git
cd karaoke_pds
```

3. Crie e ative um ambiente virtual e instale as dependências:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

4. (Opcional) Pré-compile os módulos para bytecode e rode os testes para validar a instalação:

```bash
python -m compileall -q main.py src scripts experiments tests
python -m unittest discover -s tests -t .
```

5. Execute o jogo:

```bash
python main.py
```

> Dica (Linux): se o microfone não for detectado, liste os dispositivos com `python main.py --listar-dispositivos` e selecione o correto com `--dispositivo <indice_ou_nome>`. Em sistemas com PipeWire/PulseAudio, o dispositivo `pulse` ou `default` costuma funcionar. Verifique também se o seu usuário pertence ao grupo `audio` (`groups $USER`).

Nas próximas execuções, basta reativar o ambiente virtual antes de rodar:

```bash
cd karaoke_pds
source .venv/bin/activate
python main.py
```

### Windows 10/11

1. Instale o [Python 3.10+](https://www.python.org/downloads/) (marque a opção **"Add python.exe to PATH"** durante a instalação) e o [Git](https://git-scm.com/download/win). Alternativamente, pelo `winget`:

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
```

> No Windows, as bibliotecas PortAudio e libsndfile já vêm embutidas nos pacotes `sounddevice` e `soundfile` instalados pelo `pip`; não é necessário instalar nada adicional.

2. Clone o repositório e acesse a pasta do projeto (PowerShell):

```powershell
git clone https://github.com/lobrug/karaoke_pds.git
cd karaoke_pds
```

3. Crie e ative um ambiente virtual e instale as dependências:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Se o PowerShell bloquear a ativação do ambiente virtual com erro de *execution policy*, execute uma vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` ou use o Prompt de Comando (`cmd`) com `.venv\Scripts\activate.bat`.

4. (Opcional) Pré-compile os módulos para bytecode e rode os testes para validar a instalação:

```powershell
python -m compileall -q main.py src scripts experiments tests
python -m unittest discover -s tests -t .
```

5. Execute o jogo:

```powershell
python main.py
```

Nas próximas execuções, basta reativar o ambiente virtual antes de rodar:

```powershell
cd karaoke_pds
.venv\Scripts\Activate.ps1
python main.py
```

### Opções de execução (Linux e Windows)

Os comandos abaixo valem para os dois sistemas, com o ambiente virtual ativado.

Parâmetros opcionais de linha de comando:

```bash
python main.py --dificuldade facil --jogador "Nome" --latencia-ms 0 --guia
python main.py --melodia "assets/songs/Green Day - Basket Case.kar" --dispositivo 1 --relogio auto
```

Executar em modo de simulação (abre a interface gráfica com voz sintética, sem microfone):

```bash
python main.py --simular
python main.py --simular --desvio-cents 0 --dificuldade dificil
```

Executar em modo sem interface gráfica (*headless*, imprime resumo e métricas em JSON):

```bash
python main.py --sem-ui
```

> Observação: partidas completas atualizam o arquivo de ranking configurado. Para testar `--sem-ui` sem alterar `assets/ranking.json`, utilize `--ranking caminho_temporario.json`.

Listar os dispositivos de áudio disponíveis no sistema:

```bash
python main.py --listar-dispositivos
```

Executar os testes automatizados (`88` testes) e os scripts experimentais:

```bash
python -m unittest discover -s tests -t .
python -m experiments.compare_pitch
python -m tests.benchmark_pitch
```

## Como jogar

- **Seleção de músicas**: no menu inicial, navegue pelo catálogo com `↑`/`↓` (`W`/`S`) ou com o mouse. Pressione `/` para buscar por título ou artista, `TAB` para alternar entre o ranking da música e o ranking geral, e `N` para editar o nome do jogador.
- **Áudio, voz-guia, tom e latência**: para usar um dispositivo específico do PortAudio, consulte o índice em `--listar-dispositivos` e passe `--dispositivo <indice_ou_nome>`. No menu, pressione `G` (ou clique em `GUIA`) para ligar/desligar a melodia-guia, use `-` / `+` / `0` (ou os 12 botões de tonalidade) para transpor o tom entre `-6` e `+6` semitons, ajuste a compensação manual de latência em `-25` / `+25` (`-200` a `+500 ms`) ou pressione `C` (`CALIBRAR`) ao usar caixas de som.
- **Dificuldade e início**: escolha a dificuldade com `←`/`→` (`A`/`D`), teclas `1`, `2`, `3` ou clique em `FÁCIL`, `MÉDIO` ou `DIFÍCIL`. Pressione `Enter`, `Espaço` ou clique em `JOGAR` para iniciar a partida, e `Esc` para cancelar ou sair.
- **Pista de notas e afinação**: após a contagem regressiva, acompanhe as barras horizontais até a linha vertical de leitura e a letra destacada sílaba a sílaba na parte inferior. O cursor indica a altura da voz e o afinador mostra a nota-alvo, a nota detectada e o erro em cents; o sistema aceita canto em qualquer oitava equivalente.
- **Pontuação e combo**: cada nota recebe `Perfeito`, `Bom` ou `Errou` conforme afinação e tempo de entrada. A pontuação varia de `0` a `1.000`, acertos seguidos aumentam o combo, e partidas completas válidas são salvas no ranking local com conceitos de `SS` a `C` (`R` repete a música e `M` retorna ao menu).
- **Adição de músicas MIDI/KAR**: basta colocar arquivos `.mid`, `.midi` ou `.kar` em `assets/songs/` (com `.lrc` ou `.wav` homônimo opcional e capa correspondente em `assets/covers/`) para que apareçam automaticamente no catálogo, ou abri-los diretamente com `python main.py --melodia <arquivo>`.
