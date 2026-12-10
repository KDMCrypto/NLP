from typing import Annotated

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from .config import FETCH_MAX_CHARS, FETCH_TIMEOUT, FETCH_TOTAL_CHARS

BINARY_TYPES = {
    "application/octet-stream",
    "application/pdf",
    "application/zip",
    "application/gzip",
    "application/x-gzip",
    "application/x-tar",
    "application/x-7z-compressed",
    "application/x-rar-compressed",
    "application/msword",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/wasm",
    "application/x-msdownload",
    "application/vnd.android.package-archive",
}
BINARY_PREFIXES = ("image/", "audio/", "video/", "font/", "model/")

_remaining_chars = FETCH_TOTAL_CHARS


def reset_fetch_budget():
    global _remaining_chars
    _remaining_chars = FETCH_TOTAL_CHARS


def html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.extract()
    return soup.get_text("\n")


@tool("fetchURL")
def fetch_url(
    url: Annotated[str, "Абсолютный адрес страницы в сети, начинающийся с http:// или https://"],
) -> str:
    """Скачивает страницу по указанному адресу и возвращает её содержимое в виде текста.

    Вызывай этот тул, когда пользователь спрашивает о содержимом страницы или
    даёт ссылку. Не выдумывай содержимое страниц — сначала вызови fetchURL.
    Если в ответе написано BINARY_CONTENT, ссылка ведёт на бинарный файл:
    не открывай её снова, подумай ещё раз хорошенько и выбери текстовую
    страницу либо честно объясни пользователю ограничение.
    """
    print(f"[тул] fetchURL: {url}")

    global _remaining_chars

    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "ERROR: нужен абсолютный адрес, начинающийся с http:// или https://"

    if _remaining_chars <= 0:
        return (
            "BUDGET_EXHAUSTED: лимит текста на один запрос исчерпан. "
            "Не открывай новые страницы, используй уже полученные данные и ответь пользователю."
        )

    try:
        response = requests.get(
            url,
            timeout=FETCH_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0 (lab6 fetchURL)"},
        )
    except requests.RequestException as error:
        # ошибку возвращаем текстом, чтобы агент мог выбрать другой адрес
        return f"ERROR: не удалось скачать страницу: {error}"

    if response.status_code >= 400:
        return f"ERROR: сервер вернул код {response.status_code} для адреса {url}"

    content_type = response.headers.get("Content-Type", "")
    mime = content_type.split(";")[0].strip().lower()

    # бинарные данные модели не отдаём, просим подумать ещё раз и взять текстовую страницу
    if mime.startswith(BINARY_PREFIXES) or mime in BINARY_TYPES:
        return (
            f"BINARY_CONTENT: адрес {url} отдал бинарные данные "
            f"(Content-Type: {mime}). Показать их в виде текста невозможно. "
            "Не открывай эту ссылку снова. Подумай ещё раз хорошенько и выбери "
            "текстовую страницу, либо объясни пользователю, что этот ресурс "
            "нельзя прочитать как текст."
        )

    # если charset не указан, определяем кодировку по содержимому
    if "charset=" not in content_type.lower():
        response.encoding = response.apparent_encoding or "utf-8"
    text = html_to_text(response.text) if "html" in mime else response.text
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)

    if not text:
        return f"ERROR: страница {url} не содержала читаемого текста"

    limit = min(FETCH_MAX_CHARS, _remaining_chars)
    if len(text) > limit:
        text = text[:limit] + f"\n\n[...обрезано до {limit} символов]"
    _remaining_chars = max(0, _remaining_chars - len(text) - 80)

    print(f"[тул] получено {len(text)} символов (Content-Type: {content_type})")
    return (
        f"Адрес: {url}\n"
        f"Код ответа: {response.status_code}\n"
        f"Content-Type: {content_type}\n\n"
        f"{text}"
    )
