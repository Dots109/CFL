from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import requests


DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:0.5b")
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", "reports"))


PROMPTS: list[str] = [
    "Привет! Представься и коротко расскажи, что ты умеешь.",
    "Объясни простыми словами, что такое киберфизическая система.",
    "Напиши функцию на Python, которая возвращает n-ое число Фибоначчи.",
    "Переведи на английский: 'Сегодня хорошая погода, и я иду гулять в парк.'",
    "Перечисли пять основных отличий TCP от UDP.",
    "Какие существуют способы борьбы со спамом в SMS? Ответь кратко списком.",
    "Сгенерируй короткое (2 предложения) описание товара: беспроводные наушники.",
    "Реши уравнение 2*x + 5 = 17 и объясни шаги.",
    "Предложи идею pet-проекта на Python уровня middle-разработчика.",
    "Ответь одним словом: столица Австралии?",
]


def build_generate_url(base_url: str) -> str:
    """Построить URL для эндпоинта `/api/generate` Ollama.

    :param base_url: Базовый URL сервера Ollama (например, ``http://localhost:11434``).
    :return: Полный URL эндпоинта генерации.
    """

    return base_url.rstrip("/") + "/api/generate"


def wait_for_ollama(base_url: str, timeout_s: int = 180) -> None:
    """Дождаться готовности сервера Ollama.

    Периодически опрашивает корневой эндпоинт до получения HTTP 200 или до
    истечения таймаута. Используется, чтобы клиент не падал, пока сервер
    ещё поднимается.

    :param base_url: Базовый URL сервера Ollama.
    :param timeout_s: Максимальное время ожидания в секундах.
    :raises RuntimeError: Если сервер не стал доступен за ``timeout_s``.
    """

    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            resp = requests.get(base_url, timeout=5)
            if resp.status_code == 200:
                return
        except requests.RequestException as err:
            last_err = err
        time.sleep(2)
    raise RuntimeError(
        f"Ollama-сервер не стал доступен по {base_url} за {timeout_s}s. "
        f"Последняя ошибка: {last_err!r}"
    )


def ask_llm(
    prompt: str,
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout_s: int = 600,
    max_retries: int = 2,
) -> str:
    """Отправить один запрос к LLM на сервере Ollama и получить ответ.

    Использует эндпоинт ``POST /api/generate`` в неблокирующем (без стриминга)
    режиме, что возвращает весь ответ одним JSON-объектом.

    При ``ReadTimeout`` или ``ConnectionError`` выполняется до ``max_retries``
    повторов. Это нужно, так как первые один-два запроса к свежезапущенному
    Ollama на CPU могут долго обрабатываться из-за прогрева модели (cold start).

    :param prompt: Текст запроса к LLM.
    :param base_url: Базовый URL Ollama-сервера.
    :param model: Имя модели, уже скачанной в Ollama (например, ``qwen2.5:0.5b``).
    :param timeout_s: Таймаут HTTP-запроса в секундах.
    :param max_retries: Сколько раз повторить запрос при сетевом таймауте.
    :return: Строка-ответ LLM (поле ``response`` из JSON-ответа Ollama).
    :raises requests.HTTPError: При получении HTTP-ошибки от сервера.
    :raises requests.RequestException: Если все попытки завершились ошибкой сети.
    """

    url = build_generate_url(base_url)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
    }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 2):
        try:
            response = requests.post(url, json=payload, timeout=timeout_s)
            response.raise_for_status()
            data = response.json()
            return str(data.get("response", "")).strip()
        except (requests.ReadTimeout, requests.ConnectionError) as err:
            last_err = err
            print(
                f"    ! сетевой таймаут/обрыв (попытка {attempt}/{max_retries + 1}): {err!r}",
                flush=True,
            )
            time.sleep(3)
    assert last_err is not None
    raise last_err


def warmup_model(
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
) -> None:
    """Прогреть модель коротким холостым запросом.

    Первый запрос после старта Ollama обычно «холодный» — модель загружается
    с диска в RAM, из-за чего может не уложиться в таймаут. Warm-up делает
    дешёвый запрос (1 токен), чтобы последующий основной цикл работал
    быстро и без таймаутов.

    :param base_url: Базовый URL Ollama-сервера.
    :param model: Имя модели.
    """

    print("Прогреваю модель (warm-up)...", flush=True)
    try:
        ask_llm(
            "ping",
            base_url=base_url,
            model=model,
            timeout_s=900,
            max_retries=3,
        )
        print("Модель прогрета.\n", flush=True)
    except Exception as err:
        print(f"Warm-up не удался, продолжаю без него: {err!r}\n", flush=True)


def run_inference(
    prompts: Iterable[str],
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
) -> list[tuple[str, str]]:
    """Прогнать набор запросов через LLM и вернуть пары (запрос, ответ).

    :param prompts: Итерация по строкам запросов.
    :param base_url: Базовый URL Ollama-сервера.
    :param model: Имя модели LLM в Ollama.
    :return: Список кортежей (запрос, ответ LLM).
    """

    results: list[tuple[str, str]] = []
    for idx, prompt in enumerate(prompts, start=1):
        print(f"[{idx}] -> {prompt}", flush=True)
        try:
            answer = ask_llm(prompt, base_url=base_url, model=model)
        except Exception as err:
            answer = f"<ОШИБКА инференса: {err!r}>"
        print(f"[{idx}] <- {answer[:120]}{'...' if len(answer) > 120 else ''}\n", flush=True)
        results.append((prompt, answer))
    return results


def save_markdown_report(pairs: list[tuple[str, str]], path: Path) -> None:
    """Сохранить отчёт инференса в формате Markdown.

    Отчёт представляет собой таблицу с двумя столбцами: запрос и ответ LLM.
    Многострочные ответы экранируются (переносы заменяются на ``<br>``), чтобы
    таблица корректно отображалась в Markdown.

    :param pairs: Список пар (запрос, ответ LLM).
    :param path: Путь для сохранения ``.md`` файла.
    """

    path.parent.mkdir(parents=True, exist_ok=True)

    def _md_escape(text: str) -> str:
        """Экранировать текст для ячейки Markdown-таблицы."""

        return (
            text.replace("|", "\\|")
            .replace("\r\n", "\n")
            .replace("\n", "<br>")
        )

    lines: list[str] = []
    lines.append("# Отчёт инференса Qwen2.5:0.5B (Ollama)")
    lines.append("")
    lines.append(f"- Модель: `{DEFAULT_MODEL}`")
    lines.append(f"- Сервер: `{DEFAULT_OLLAMA_URL}`")
    lines.append(f"- Количество запросов: {len(pairs)}")
    lines.append("")
    lines.append("| # | Запрос к LLM | Вывод LLM |")
    lines.append("|---|--------------|-----------|")
    for idx, (prompt, answer) in enumerate(pairs, start=1):
        lines.append(f"| {idx} | {_md_escape(prompt)} | {_md_escape(answer)} |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def save_csv_report(pairs: list[tuple[str, str]], path: Path) -> None:
    """Сохранить отчёт инференса в формате CSV (utf-8, разделитель запятая).

    :param pairs: Список пар (запрос, ответ LLM).
    :param path: Путь для сохранения ``.csv`` файла.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp, quoting=csv.QUOTE_ALL)
        writer.writerow(["prompt", "llm_response"])
        writer.writerows(pairs)


def save_json_report(pairs: list[tuple[str, str]], path: Path) -> None:
    """Сохранить отчёт инференса в формате JSON (для программной обработки).

    :param pairs: Список пар (запрос, ответ LLM).
    :param path: Путь для сохранения ``.json`` файла.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    data = [{"prompt": p, "llm_response": a} for p, a in pairs]
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    """Точка входа: ожидает сервер, прогоняет запросы, сохраняет отчёты.

    :return: Код выхода процесса (0 — успех).
    """

    print(f"OLLAMA_URL = {DEFAULT_OLLAMA_URL}")
    print(f"OLLAMA_MODEL = {DEFAULT_MODEL}")
    print("Жду готовности Ollama-сервера...")
    wait_for_ollama(DEFAULT_OLLAMA_URL)
    print("Ollama доступен.\n")

    warmup_model(base_url=DEFAULT_OLLAMA_URL, model=DEFAULT_MODEL)

    pairs = run_inference(PROMPTS, base_url=DEFAULT_OLLAMA_URL, model=DEFAULT_MODEL)

    md_path = REPORTS_DIR / "report.md"
    csv_path = REPORTS_DIR / "report.csv"
    json_path = REPORTS_DIR / "report.json"

    save_markdown_report(pairs, md_path)
    save_csv_report(pairs, csv_path)
    save_json_report(pairs, json_path)

    print(f"\nОтчёты сохранены в каталог: {REPORTS_DIR.resolve()}")
    print(f"  - {md_path.name}")
    print(f"  - {csv_path.name}")
    print(f"  - {json_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
