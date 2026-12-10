# xreal-tts — офлайн-синтез русской речи (TTS) для XREAL One Pro

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Самодостаточный нативный C99 + ARM64 NEON комбайн для озвучивания русского текста (в том числе ответов LLM) прямо на очках **XREAL One Pro** (`4× Cortex-A53`, `aarch64`, `glibc 2.25`, 238 МБ Linux RAM).

- **Быстрее реального времени в 2–2,5× на CPU очков:** `RTF 0.41–0.48` при 48 кГц (с потоковым `--play` первый звук идёт сразу после 1-го чанка).
- **Минимальная память:** пик **`VmHWM = 43–46 МБ`** (при бюджете 100 МБ), старт за **`1–2 мс`** (`mmap`).
- **Все 5 оригинальных голосов Silero v5.6 RU без переобучения:** `xenia`, `aidar`, `baya`, `kseniya`, `eugene`.
- **Встроенные ударения и подготовка текста:** родная нейросеть ударений Silero (FastText EmbeddingBag INT8 + 4-слойный MLP, вшита в `silero_v56_q8.bin`) + `mmap`-словарь ёфикации и исключений `stress.bin` (`131 920` слов для `ё`, `19 660` исключений) + нормализация чисел и естественные паузы на знаках препинания.
- **Ноль тяжёлых зависимостей:** бинарник весит **95 КБ**, не требует PyTorch, ONNX Runtime, ExecuTorch или Python.

## Реальные замеры на XREAL One Pro

Тестовая фраза (8,76–10,28 с речи, 48 кГц, 3 предложения с числами, ёфикацией и паузами):
`«Привет! Сейчас две тысячи двадцать шестой год, на очках осталось 136 мегабайт. Всё работает локально, быстро и без интернета.»`

| Режим CPU | Голос | Загрузка | Синтез | Аудио | **RTF** | `VmRSS` | **`VmHWM` (пик)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **1272 МГц**, 4 потока | `xenia` | 0,002 с | 4,236 с | 8,76 с | **0,483** (2,07×) | 39,9 МБ | **43,4 МБ** |
| **1584 МГц**, 4 потока | `xenia` | 0,002 с | 3,571 с | 8,76 с | **0,407** (2,45×) | 39,8 МБ | **43,0 МБ** |
| **1584 МГц**, 4 потока | `aidar` | 0,001 с | 4,666 с | 10,28 с | **0,454** (2,20×) | 41,6 МБ | **45,7 МБ** |

Разбивка времени (`xenia`, 1584 МГц): `dur/pitch = 0,14 с`, `encoder = 0,11 с`, `decoder = 1,56 с`, `Vocos backbone (INT8×INT8 NEON) = 1,40 с`, `head + iSTFT = 0,36 с`.

## Как устроен комбайн

1. **`export_model.py`** выгружает оригинальный `v5_6_ru.pt` в компактный `mmap`-файл `silero_v56_q8.bin` (**23,0 МиБ** вместо ~91 МБ fp32):
   - Крупные матрицы весов (`encoder`, `decoder`, `Vocos ConvNeXt`, `head`) квантуются в per-row symmetric INT8 (`[-127, 127]` + `f32` scale на строку, SNR ~46 дБ на Vocos, корреляция формы волны с оригинальным PyTorch > 0,90).
   - `dur_predictor`, `pitch_predictor`, `LayerNorm`, `Embedding`, `dwconv` и `bias` остаются в `fp32`.
   - Удалён неиспользуемый в графе Silero v5.6 слой `decoder.shorten_layers.0` и обрезаны лишние хвосты `pos_encoder.pe`.
2. **`silero.h`** — чистый C99 движок FastPitch + Vocos:
   - 4×4 register-blocked ARM64 NEON GEMM с L2-тайлингом (`TB=32` кадра, ≤192 КБ в общем L2-кэше 4× Cortex-A53) и деквантизацией 4 строк весов в L1-кэш раз на блок.
   - Параллельные потоки (`pthreads`) на GEMM, ConvNeXt `dwconv+LayerNorm`, быстрый `GELU` и `iSTFT`.
3. **`fft2400.h`** — точный mixed-radix Stockham IRFFT на `N = 2400 = 5 × 5 × 3 × 2⁵` (`hop = 600`, `48 кГц`).
4. **`stress.h`** — `mmap`-поиск по бинарному `stress.bin` (формат `RVSB` из `ruvoice-tts`) + нормализатор чисел и пунктуации.
5. **`xrealtts.c`** — CLI, разгон CPU до 1272/1584 МГц с автовозвратом (`atexit`), сохранение WAV и прямой вывод в динамики очков через `libaudio.so` (`NRAudioPlayWavFile`).

## Сборка и подготовка модели

### 1. Экспорт весов Silero v5.6 (один раз на ПК/Mac)

```sh
curl -L -o v5_6_ru.pt https://models.silero.ai/models/tts/ru/v5_6_ru.pt
python3 export_model.py v5_6_ru.pt silero_v56_q8.bin
```

По желанию положите рядом `stress.bin` (из `ruvoice-tts`) для автоматической ёфикации и словаря исключений ударений.

### 2. Сборка бинарника

```sh
# Для XREAL One Pro (aarch64, glibc 2.25, Cortex-A53 NEON) — нужен zig
./build.sh

# Локально на macOS / Linux (для проверки)
./build.sh --host
```

### 3. Запуск на очках

Скопируйте `xrealtts`, `silero_v56_q8.bin` и `stress.bin` в `/usrdata/opt/var/tts/`:

```sh
# Сохранить в WAV
/usrdata/opt/var/tts/xrealtts --voice=xenia --out=/tmp/out.wav "Привет! Всё работает локально."

# Озвучить напрямую в динамики очков
echo "Ответ от нейросети готов." | /usrdata/opt/var/tts/xrealtts --voice=aidar --play

# Максимальная скорость (1584 МГц)
/usrdata/opt/var/tts/xrealtts --freq=1584 --threads=4 --voice=xenia --play "Готово!"
```

Доступные голоса: `xenia`, `aidar`, `baya`, `kseniya`, `eugene`.

## Лицензии

- Исходный код `xreal-tts` (`*.c`, `*.h`, `export_model.py`, `build.sh`): **MIT**.
- Веса модели **Silero TTS v5.6** (`v5_6_ru.pt` → `silero_v56_q8.bin`) распространяются авторами Silero по лицензии **CC BY-NC-SA 4.0** и в репозиторий не включаются.
- Словарь `stress.bin` собирается из ресурсов `ruvoice-tts` (см. лицензии в `ruvoice-tts`).

## Поддержать проект

Проект делается в свободное время и бесплатно. Если он сэкономил вам время — можно отблагодарить:

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Спонсорство по желанию: код и релизы остаются открытыми для всех.
