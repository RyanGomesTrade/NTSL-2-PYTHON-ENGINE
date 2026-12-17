# The South Krenak NTSL Engine

Roda estratégias escritas em **NTSL** (a linguagem do Profit) em Python, fora do
Profit. Ele compila o `.ntsl`, simula candle a candle e mostra as operações e as
estatísticas.

> Projeto independente, sem vínculo com a Nelogica. "Profit" e "NTSL" pertencem
> aos seus donos. Uso educacional: isto não é recomendação de investimento, e
> resultado simulado não garante resultado real.

## Começar

Precisa de Python 3.11 ou mais novo.

```
git clone https://github.com/RyanGomesTrade/NTSL-2-PYTHON-ENGINE.git
cd NTSL-2-PYTHON-ENGINE
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python examples/rodar.py examples/cruzamento_medias.ntsl tests/equivalence/data/sintetico_1min.csv
```

No Linux, a ativação é `source .venv/bin/activate`.

Para usar os seus dados, exporte os candles do Profit em CSV e troque o segundo
arquivo. O leitor detecta separador, codificação e formato de número.

## O que tem aqui

| Pasta | Conteúdo |
|---|---|
| `engine/ntsl` | compilador (lexer, parser, análise semântica), biblioteca de funções e runtime |
| `engine/execution` | ordens, corretora simulada, posição, carteira, taxa e derrapagem |
| `engine/strategy`, `engine/backtest.py` | laço da simulação e adaptador das estratégias NTSL |
| `engine/statistics`, `engine/risk`, `engine/instruments` | estatísticas, limites de risco e valor do ponto (WIN e WDO) |
| `engine/renko` | monta boxes Renko a partir de candles de 1 minuto |
| `engine/csv_converter.py` | leitor de CSV do Profit |
| `docs` | matriz de compatibilidade e guia de migração |
| `examples` | exemplo didático e o script que roda uma estratégia |

## O que ele não faz

- **Não opera ao vivo.** Só simula.
- **Não desenha gráfico.** As funções de desenho compilam, mas só registram valores.
- **Não é idêntico ao Profit.** Nas comparações feitas durante o desenvolvimento
  com operações reais do Profit, o resultado em dinheiro ficou em torno de 79% a
  82% do real. Com candles não dá para saber a ordem dos negócios dentro do
  minuto, e isso pesa mais em preço médio, alvos curtos e Renko.
- **Só o ativo carregado tem dados.** Estratégias com vários ativos rodam com limites.

As regras do Renko são uma hipótese calibrada com dados reais, e não uma regra
oficial da Nelogica.

## Testes

```
pytest -n auto
```

Os dados dos testes são **sintéticos**. A comparação com operações do Profit é
pulada enquanto ninguém colocar um gabarito (veja `tests/equivalence/cases/README.md`).

Os comentários do código citam "Rodada N": são as etapas do histórico de
desenvolvimento, que não faz parte deste repositório.

## Licença

[MIT](LICENSE): pode usar, modificar e distribuir, mantendo o aviso de autoria.
