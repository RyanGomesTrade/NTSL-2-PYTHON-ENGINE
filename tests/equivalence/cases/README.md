# Casos de teste da mecânica do motor

Cada pasta testa um mecanismo só (ordem a mercado, um indicador, um tipo de
stop), do simples para o composto. Todas usam os candles sintéticos de
`../data/`, criados por `gerar_dados.py`.

| Arquivo | Conteúdo |
|---|---|
| `strategy.ntsl` | o script executado |
| `config.json` | símbolo, tempo gráfico, capital e arquivo de candles |
| `profit_trades.csv` | opcional: operações reais do Profit para comparar |

Sem `profit_trades.csv`, o teste de comparação é **pulado**, e não aprovado.
Para comparar com o Profit, coloque os candles do mesmo período na pasta,
aponte `candles_file` para eles e inclua `profit_trades.csv` com as colunas
`direction,entry_time,entry_price,exit_time,exit_price,quantity,pnl`
(`direction` é `compra` ou `venda`; `pnl` em pontos).

Não publique exportações do Profit sem limpar: elas trazem a conta e o titular.
