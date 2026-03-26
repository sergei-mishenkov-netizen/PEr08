# Запуск проекта на Mac (только OpenAI, `assistant_api`)

**Полный порядок смены темы и базы знаний:** см. файл `ПОРЯДОК_АДАПТАЦИИ.md` в корне проекта.

## Что понадобится

- **Python 3.11+** (проверка: `python3 --version`)
- Файл **`.env`** в корне папки `PEr08 (адаптация)` с ключом `OPENAI_API_KEY` (можно скопировать из `.env.example`)

## Первый раз: окружение и зависимости

В терминале перейдите в корень проекта (туда, где лежит `requirements.txt`), затем:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Создайте `.env` и вставьте ключ:

```bash
cp .env.example .env
# Откройте .env в редакторе и укажите OPENAI_API_KEY=...
```

## Запуск ассистента

Из **корня проекта** (где `requirements.txt`):

```bash
source .venv/bin/activate
python3 assistant_api/app.py
```

Завершение работы: команда `exit` в чате или Ctrl+C.

Специальные команды в чате: `stats`, `clear` (только кеш), **`rebuild`** — пересобрать индекс из текущего `docs.txt` и очистить кеш (спросит подтверждение; пойдут запросы к API на эмбеддинги).

## После полной замены текста в `assistant_api/data/docs.txt`

Старый индекс и кеш **сами не обновятся**. Удобный способ:

```bash
source .venv/bin/activate
python3 assistant_api/rebuild_index.py
```

Либо запустите ассистента и введите команду **`rebuild`** (с подтверждением).

Вручную по-прежнему можно удалить папку **`assistant_api/chroma_db/`** и файл **`assistant_api/api_rag_cache.db`**, затем снова запустить `app.py` — индекс создастся при первом старте, если коллекция пустая.

Пересборка может занять время и списать лимиты API на эмбеддинги.

## Оценка через RAGAS (по желанию)

```bash
source .venv/bin/activate
cd assistant_api
python3 evaluate_ragas.py
```

---

Если `python3` указывает не на 3.11, используйте полный путь к нужному интерпретатору или установите Python с [python.org](https://www.python.org/downloads/macos/) / через Homebrew (`brew install python@3.11`).
