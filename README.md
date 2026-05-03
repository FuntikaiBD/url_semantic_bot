# Telegram-бот для семантической проверки ссылок https://t.me/URL_semantic_bot

Проект классифицирует ссылку по тексту строке URL и относит её к одному из классов:

- `benign`
- `phishing`
- `malware`
- `defacement`

Проверяет только по текстовому названию ссылки,

- не открывает сайт,
- не скачивает страницу,
- не проверяет сертификаты,
- не делает sandbox-анализ.

В проект уже вложена предобученная baseline-модель`models/url_semantic_cnn.pt`на датасете из `URLs.zip`

---

# Быстрый запуск без переобучения

## 1. Проверка предобученной модели

В нужно выполнить:

```bash
python predict.py --url "paypal-security-check-login.com"
```

Вывод:

```json
{
  "url": "paypal-security-check-login.com",
  "predicted_label": "phishing",
  "confidence": 0.73,
  "probabilities": {
    "benign": 0.07,
    "defacement": 0.08,
    "malware": 0.12,
    "phishing": 0.73
  }
}
```

---

# Запуск Telegram-бота локально

## 1. Создание бота в Telegram

В Telegram нужно через BotFather создать бота и скопировать BOT_TOKEN

## 2. Вставить токен

В файле`.env`нужно вставить токен

Содержимое:

```env
BOT_TOKEN=твой_токен_от_BotFather
MODEL_PATH=models/url_semantic_cnn.pt
```

## 3. Запустить бота

В терминале:

```bash
python bot.py
```

Если всё хорошо, бот запустится и начнёт polling.

- Можно отправить боту в телеграмме после старта ссылку, например:
  - `google.com`

---

# Переобучение модели на своём дата-сете

## 1. Нужно положить свой архив в корень проекта

Внутри должен быть CSV с колонками`url`,`type`

## 2. Запуск обучения

```bash
python train.py --dataset archive.zip --output-dir models --epochs 10 --batch-size 512
```

- `--dataset archive.zip` — путь к архиву с датасетом
- `--output-dir models` — куда сохранить модель
- `--epochs 10` — количество эпох обучения
- `--batch-size 512` — размер батча

После обучения появятся:
- `models/url_semantic_cnn.pt`
- `models/metrics.json`

---

# Как устроена модель

Используется CharCNN:
1. ссылка приводится к нижнему регистру;
2. убирается `http://`, `https://`, `ftp://`, `www.`, пробелы по бокам;
3. строка режется до фиксированной длины;
4. каждый символ превращается в индекс;
5. нейросеть делает:
   - embedding символов,
   - несколько 1D-свёрток по символам,
   - max-pooling,
   - полносвязные слои,
   - выдаёт вероятности классов.

Модель видит:
- подозрительные шаблоны,
- доменные куски,
- части пути,
- токены вроде `login`, `secure`, `update`, `bank`, `verify`, и похожие паттерны.

---

# Быстрые команды

## Локальная проверка модели
```bash
python predict.py --url "google.com"
```

## Обучение
```bash
python train.py --dataset archive.zip --output-dir models --epochs 10 --batch-size 512
```

## Запуск бота
```bash
python bot.py
```

## Создание и запуск docker-контейнера
```bash
docker compose up --build
```