# Kazakhstan FX case study

The study asks how execution latency changes market-making policy rankings in a tenge-denominated scenario. The National Bank of Kazakhstan's dated reference-rate feed supplies the starting price. KASE's public foreign-currency page supplies venue context, including instruments such as `USDKZT_TOM` and published trading summaries. Order arrivals, volumes, spreads, and latency assumptions in the tenge experiment are synthetic. The reported P&L describes that experiment. [National Bank exchange rates](https://nationalbank.kz/en/exchangerates/ezhednevnye-oficialnye-rynochnye-kursy-valyut) · [KASE foreign-currency market](https://kase.kz/en/markets/foreign-currencies/)

## Reproduce the reference price

```bash
mkdir -p artifacts/kz-anchored
python -m steppe_mm.kazakhstan --date 2025-01-15 --currency USD \
  > artifacts/kz-anchored/nbk-reference.json
```

For 15 January 2025, the official value is **530.24 KZT per USD**. The CLI verifies the date, divides the published rate by its quoted currency quantity, and writes the source URL and SHA-256 digest. The experiment uses a one-tiyn price grid and an initial midpoint of 53,024 tiyn. The grid is a simulation parameter. Keep a saved official response and use `--xml` to repeat the transformation offline. [Dated National Bank XML](https://nationalbank.kz/rss/get_rates.cfm?fdate=15.01.2025)

```bash
python -m steppe_mm.experiment --output artifacts/kz-anchored \
  --initial-mid 53024 --tick-size 1 --seed 42 --data-seed 20250115 \
  --train-sessions 12 --test-sessions 8 --events 16000 \
  --total-steps 32768 --rollout-steps 512 --batch-size 64 \
  --maker-fee 0.10 --liquidation-fee 0.15 \
  --train-latency-ns 100000 --eval-latency-ns 0 100000 500000 2000000
```

One input price unit is one tiyn. Cash figures are therefore in tiyn, and derived training rewards use ticks. The experiment's fees and liquidity parameters are illustrative. Testing on actual KASE queues requires a continuous, authorized order-by-order feed with order identifiers, exchange timestamps, and venue-specific priority and fee rules. Public daily rates and trade summaries lack this information.

## Учебный разбор для сообщества nFactorial

Формат разбора подходит для портфолио и технического обсуждения в сообществе nFactorial. За короткую демонстрацию можно восстановить очередь по нескольким сообщениям, показать сделку перед нашей заявкой и после неё, затем сравнить одну и ту же политику при разных задержках. Открытые материалы nFactorial Incubator дают контекст для инженерного разбора и самостоятельного проекта. [nFactorial School](https://www.nfactorial.school/) · [Открытые материалы nFactorial Incubator](https://github.com/nfactorial-incubator/2023-backend)

1. Запустите тесты реплея и объясните, почему отмена заявки впереди улучшает позицию в очереди, но сама по себе не приводит к исполнению.
2. Воспроизведите курс Нацбанка и сравните PPO с фиксированными котировками и правилом с перекосом по позиции.
3. Покажите, как меняются исполнение, просадка и итоговый P&L при росте задержки. Укажите, какие выводы потребуют реальных заявок KASE и данных о комиссиях.

## Volatility-aware follow-up

Add `--avellaneda-stoikov` to the experiment command and use a fresh output directory. This repeats the eight held-out tapes and includes a policy that widens its quotes when recent midpoint variance increases. At 100 µs it earned **156.15 tiyn** in mean closeout P&L, compared with **93.36** for PPO and **380.78** for inventory skew. Its mean absolute inventory was **0.35 units** versus **0.76** for inventory skew. At 2 ms it had the highest mean cumulative inventory-penalized reward among the quoting policies. The previously published policy outcomes reproduced exactly with the same seeds and settings. [Additional results and per-session metrics](evidence/synthetic-kzt-volatility-baseline.json)
