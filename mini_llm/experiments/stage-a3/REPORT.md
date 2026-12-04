# Stage A.3 — Mini LLM baseline

На Apple M4 завершены 3,000 обновлений с batch size 16 и seed 42. На полном held-out split MPS дал loss 1.5993, perplexity 4.9495 и 2.3073 bits/byte. Модель предсказывает следующий символ Tiny Shakespeare.

## Цель, модель и окружение

Цель — измерить качество и скорость полностью выполненного 3000-шагового baseline и сопоставить его с обоими пятишаговыми checkpoint.

Подтверждена исходная архитектура. Decoder-only Transformer, 7 501 120 параметров, char tokenizer и словарь из 65 символов, 256 позиций, embedding 320, 6 блоков, 5 голов по 64, FFN 1280 с GELU, pre-LayerNorm, обучаемое позиционное embedding, общие веса token embedding и выходного слоя, каузальный PyTorch SDPA. Инициализация Linear и Embedding использует normal(0, 0.02), bias обнуляется.

| Настройка | Значение |
|---|---|
| Batch, context, accumulation | 16 × 256, одна итерация на обновление |
| Optimizer | AdamW, weight decay 0.01, betas (0.9, 0.999), eps 1e-8, foreach=False |
| LR | 100 шагов линейного warmup, peak 3e-4, cosine decay до 3e-5 |
| Gradient clipping | L2 max norm 1.0, исключение при нечисленном norm |
| Dropout, precision | 0.1, float32, без autocast |
| RNG | Seed 42 для модели и train sampler, seed 43 для sampled validation |
| Диагностика | Валидация каждые 100 шагов по 16 батчам, checkpoint каждые 500 и в конце, памяти каждые 20 мс |
| Устройство | Apple M4, arm64, 16 GiB unified memory, PyTorch MPS, CPU threads 1, MPS fallback выключен |
| ПО | Python 3.13.9 из .venv, PyTorch 2.15.0, macOS-27.2.1-arm64-arm-64bit-Mach-O |
| Ресурсы | 5.26 GiB доступной памяти, 134.82 GiB свободного диска перед запуском |
| Исходники | 8eb310100bf649aae50bb0de2f7c949e1b651ca1 + локальный патч тренера, опубликованный последовательностью коммитов Stage A.3 |
| Preflight | pip check без конфликтов, pytest 24 passed, 13 subtests passed in 14.46s |

Tiny Shakespeare прошёл проверку SHA-256. Диапазоны [0, 1,003,854) и [1,003,854, 1,115,394) содержат соответственно 1,003,854 train и 111,540 validation токенов-символов. Декодирование воспроизвело исходные split, словарь рассчитан только по train. Окна выбираются с возвращением, поэтому processed tokens включают повторные предъявления символов. SHA-256 **86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed**.

## Пилот и полный прогон

| Метрика | Пилот, 50 шагов | Baseline, 3000 шагов |
|---|---:|---:|
| Первый train loss | 4.1949 | 4.1949 |
| Последний train loss | 2.7490 | 1.4216 |
| Последний sampled validation loss | 2.6966 | 1.5913 |
| Среднее время update, мс | 171.36 | 162.25 |
| Токенов/с по времени updates | 23,903 | 25,245 |
| Пик process RSS, MiB | 505.0 | 508.6 |
| Пик MPS tensor, MiB | 892.7 | 892.7 |
| Пик MPS driver, MiB | 1,160.0 | 1,160.0 |

Пилот использовал первые 50 шагов warmup и завершился с LR 1.5e-4. Начальная норма градиента до clipping — 7.2814. На каждом шаге trainer проверял конечность нормы градиента, а в CSV проверены конечность loss и времени. В логах нет OOM или fallback. После пилота memory_pressure -Q показал 63% свободной памяти по этому инструменту. Baseline стартовал с новой инициализации с seed 42. Пилот занял 10,534 с.

Подтверждено 3,000 шагов по CSV и состоянию AdamW. Обработано 12,288,000 токенов. Прогон занял 507.12 с, из которых 486.75 с составили синхронизированные train updates. Сквозная скорость с валидацией и записью checkpoint — 24,231 токенов/с. Нативный process lifetime peak RSS в конце — 508.6 MiB. Показатели unified memory перекрываются, поэтому их нельзя складывать. Сэмплирование через 20 мс может пропустить короткие пики.

Средний train loss первых 100 и последних 100 updates составил 2.9434 и 1.4738. Sampled held-out loss изменился с 2.5291 на шаге 100 до 1.5913 на шаге 3000. Лучшее sampled значение 1.5913 записано на шаге 3000. Финальная sampled perplexity 4.9099 рассчитана по фиксированным окнам.

![Выборочная held-out кривая](plots/validation-loss.png)

## Полная held-out оценка

| Device | Loss, nats/token | Perplexity | Bits/byte | Scored tokens | Scored UTF-8 bytes |
|---|---:|---:|---:|---:|---:|
| CPU | 1.599282 | 4.949476 | 2.307276 | 111,539 | 111,539 |
| MPS | 1.599282 | 4.949476 | 2.307276 | 111,539 | 111,539 |

Stage A оценивает все цели held-out split один раз, блоками до 256 и batch size 4. Первый символ split используется как начальный контекст.

## CPU и MPS inference

| Device | Load, ms | TTFT, ms | Generation, ms | Tokens/s | Characters/s | Peak RSS, MiB | MPS tensor, MiB | MPS driver, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 87.93 | 2.65 | 193.18 | 331.29 | 331.29 | 325.4 | N/A | N/A |
| MPS | 115.51 | 2.20 | 146.19 | 437.80 | 437.80 | 458.7 | 29.6 | 40.7 |

Один checkpoint и исторический протокол. Три промпта, 64 новых символа, temperature 0.8, top-k 20, seed 1337, 2 warmups и 5 измерений на промпт. Load измерен один раз, остальные показатели — медианы. Пики измерены отдельно от основного замера времени, в отдельном процессе с тем же workload. MPS-счётчики для CPU неприменимы.

![Сравнение инференса](plots/inference.png)

## Сравнение с пятишаговыми checkpoint

Качество в таблице взято из CPU-оценки для всех checkpoint. Каждый вариант повторно измерен на одинаковом held-out наборе и настройках текущего окружения. Дельта рассчитана как baseline − smoke. Относительная дельта нормирована на smoke. Пики инференса сравниваются для соответствующего устройства. Для исторических smoke-тренировок пик памяти недоступен.

| Smoke | Метрика | Smoke | Baseline | Дельта | Относительно |
|---|---|---:|---:|---:|---:|
| smoke-cpu | validation loss | 3.4409 | 1.5993 | -1.8416 | -53.52% |
| smoke-cpu | perplexity | 31.2159 | 4.9495 | -26.2664 | -84.14% |
| smoke-cpu | bits per byte | 4.9642 | 2.3073 | -2.6569 | -53.52% |
| smoke-cpu | cpu tokens per second | 319.1077 | 331.2921 | +12.1844 | +3.82% |
| smoke-cpu | cpu inference peak process rss (MiB) | 327.4062 | 325.4062 | -2.0000 | -0.61% |
| smoke-cpu | mps tokens per second | 439.9012 | 437.7957 | -2.1055 | -0.48% |
| smoke-cpu | mps inference peak process rss (MiB) | 458.8125 | 458.6875 | -0.1250 | -0.03% |
| smoke-cpu | mps inference peak mps allocated (MiB) | 29.5186 | 29.5859 | +0.0674 | +0.23% |
| smoke-cpu | mps inference peak mps driver allocated (MiB) | 40.7500 | 40.7344 | -0.0156 | -0.04% |
| smoke-cpu | Training peak RSS, MiB | N/A | 508.6 | N/A | N/A |
| smoke-mps | validation loss | 3.4410 | 1.5993 | -1.8418 | -53.52% |
| smoke-mps | perplexity | 31.2193 | 4.9495 | -26.2698 | -84.15% |
| smoke-mps | bits per byte | 4.9644 | 2.3073 | -2.6571 | -53.52% |
| smoke-mps | cpu tokens per second | 356.4405 | 331.2921 | -25.1484 | -7.06% |
| smoke-mps | cpu inference peak process rss (MiB) | 337.4531 | 325.4062 | -12.0469 | -3.57% |
| smoke-mps | mps tokens per second | 437.0270 | 437.7957 | +0.7687 | +0.18% |
| smoke-mps | mps inference peak process rss (MiB) | 458.9375 | 458.6875 | -0.2500 | -0.05% |
| smoke-mps | mps inference peak mps allocated (MiB) | 29.5635 | 29.5859 | +0.0225 | +0.08% |
| smoke-mps | mps inference peak mps driver allocated (MiB) | 40.7344 | 40.7344 | +0.0000 | +0.00% |
| smoke-mps | Training peak RSS, MiB | N/A | 508.6 | N/A | N/A |

Сравниваются рабочие чекпойнты. Прогоны также различаются seed, batch size и расписанием LR, поэтому вклад каждого изменения отдельно не измерен.

## Генерация и запоминание

Сохранены 18 продолжений по 128 символов на MPS. Temperature 0.5, 0.8 и 1.0, seed 42 и 1337, top-k 20. Промпты First Citizen:, ROMEO: и To be, or not to be. Ниже ROMEO: с seed 42.

### Temperature 0.5

~~~text
ROMEO:
The for the dishorow dead, for the house founds
That I would have done the world for the sea,
And the valiant of his love heard
~~~

### Temperature 0.8

~~~text
ROMEO:
Have be you here
I requeen me? Your good prince of this in here;
And is not to books by my sovereign the hand,
That you come th
~~~

### Temperature 1.0

~~~text
ROMEO:
Have be you her, if you to here be made me your hand?

MONTAGUE:
What fortunes as to would this expose for a father's
thou dead
~~~

В примерах видны признаки пьесы: имена говорящих с двоеточием (MONTAGUE, ESCALUS, QUEEN ELIZABETH), смены говорящего через пустую строку, короткие строки и слова thou, hath, anon. Модель строит местами понятные фразы, например “Speak you know you do not so?”, но теряет связь между строками. Грамматика часто ломается (“Have be you here”), встречаются выдуманные слова (“dishorow”, “worself”). В этих выборках температура 0.5 давала больше повторов служебных слов (“not so not”, “be be”), а при 1.0 встречались редкие сочетания и выдуманные слова (“asoroy”, “perfordom”). При 0.8 сохранились и ритм реплик, и грамматические сбои. В 18 примерах не видно длинных циклов букв или одной фразы. Обрыв последних слов ожидаем при фиксированном лимите длины. Эти наблюдения описывают конкретные выборки.

Самое длинное буквальное совпадение продолжения с train split составило 24 символов (".\n\nSecond Murderer:\nThe "), с held-out split — 15 символов (" thou hast the "). Учитывался точный регистр, пробелы и пунктуация, без текста промпта. Это обзор 18 выборок. Он не измеряет вероятность извлечения текста из обучающего корпуса.

Sampled validation loss снизился с 1.6170 на шаге 2500 до 1.5913 на шаге 3000, при небольших колебаниях между замерами. На этих точках не видно устойчивого роста ошибки на held-out. Тренировочный loss и validation loss измерялись с разной выборкой и режимом dropout, поэтому их разница сама по себе не диагностирует переобучение. Для траектории доступны метрики sampled validation, для полной оценки измерен финальный checkpoint. Выполнен один полный прогон, разброс между seed не оценивался.


## Воспроизведение и данные

[Команды запуска и возобновления](README.md) используют [зафиксированную конфигурацию](config.json). Команда из измеренного прогона:

~~~sh
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m mini_llm.train \
  --device mps --batch-size 16 --context 256 --seed 42 --weight-decay 0.01 \
  --eval-every 100 --checkpoint-every 500 --memory-interval-ms 20 \
  --steps 3000 --run-dir mini_llm/runs/stage-a3-reproduction/baseline
~~~

Изменения тренера опубликованы в mini_llm/train.py. Для пилота используется та же команда с 50 шагами и отдельной папкой. Перед оригинальным экспериментом и после него прошли 24 существующих теста. Перед публикацией полный набор с пятью новыми регрессионными тестами дал 29 passed, без пропусков. Проверка зависимостей прошла.

- [Сводка baseline](results/baseline-summary.json), [пилот](results/pilot-summary.json) и [точки sampled validation](results/validation-curve.csv).
- [Полный held-out, inference и пики памяти](results/quality-and-inference.json), [дельты к smoke](results/comparison.csv), [график памяти](plots/memory.png).
- [Шесть репрезентативных генераций](results/generation-examples.json). Анализ совпадений использовал все 18 локальных примеров.
- Чекпойнты, сырой CSV, трассы памяти, полный набор генераций и logs хранятся в локальной папке mini_llm/runs/20261204-stage-a3-b16-s42. SHA-256 финального чекпойнта находится в сводке baseline.

Для начинающего инженера: loss показывает, сколько вероятности модель отдаёт правильному следующему символу. Perplexity около 5 и loss 1,5993 измерены на отложенной части текста. Значит, после 3000 шагов модель лучше предсказывает символы в этих позициях. Генерации отдельно показывают, насколько это умение переносится на длинные реплики.
