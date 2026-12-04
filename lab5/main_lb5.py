import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

MODEL_NAME = "techwithsergiu/Qwen3.5-text-9B-bnb-4bit"
MODEL_LABEL = "Qwen3.5-9B"
MAX_NEW_TOKENS, COOLDOWN, PROMOTE_BOOST = 100, 4, 5.0
BAN = -float("inf")


def expand_brand(forms):
    # Функция достраивает падежные формы марок машин
    result = set(forms)
    for form in forms:
        if re.fullmatch(r"[А-Яа-яЁё]{4,}", form):
            if form.endswith("а"):
                result.update(form[:-1] + s for s in ("ы", "е", "у", "ой", "ам", "ами", "ах"))
            elif not form.endswith(("и", "о", "е", "у", "э")):
                result.update(form + s for s in ("а", "у", "ом", "е", "ы", "ов", "ам", "ами", "ах"))
    return sorted(result)

# Словарь марок
BRAND_SPECS = {
    "BMW": ("Баварский", ["BMW", "БМВ", "бэха", "бумер"]), "Mercedes": ("Штутгартский", ["Mercedes", "Mercedes-Benz", "Мерседес"]),
    "Audi": ("Кольценосный", ["Audi", "Ауди"]), "Volkswagen": ("Народный", ["Volkswagen", "Фольксваген"]),
    "Toyota": ("Императорский", ["Toyota", "Тойота"]), "Lexus": ("Самурайский", ["Lexus", "Лексус"]), "Kia": ("Сеульский", ["Kia", "Киа"]),
    "Hyundai": ("Корейский", ["Hyundai", "Хендай", "Хёндэ"]), "Nissan": ("Восточный", ["Nissan", "Ниссан"]),
    "Skoda": ("Богемский", ["Skoda", "Шкода"]), "Renault": ("Французский", ["Renault", "Рено"]), "Tesla": ("Электрический", ["Tesla", "Тесла"]),
    "Lada": ("Отечественный", ["Lada", "Лада", "ВАЗ", "Жигули"]), "Porsche": ("Спортивный", ["Porsche", "Порше"]),
    "Aston Martin": ("Агентский", ["Aston Martin", "Астон Мартин", "Астон"]), "Ford": ("Детройтский", ["Ford", "Форд"]),
    "Bentley": ("Лордский", ["Bentley", "Бентли"]), "Volvo": ("Скандинавский", ["Volvo", "Вольво"]), "Mazda": ("Ветрокрылый", ["Mazda", "Мазда"]),
    "Land Rover": ("Королевский", ["Land Rover", "Range Rover", "Ленд Ровер", "Рендж Ровер"]),
    "Mini": ("Карманный", ["Mini"]), "Honda": ("Японский", ["Honda", "Хонда"]), "Chevrolet": ("Американский", ["Chevrolet", "Chevy", "Шевроле"]),
    "Mitsubishi": ("Бриллиантовый", ["Mitsubishi", "Митсубиси", "Мицубиси"]), "Jeep": ("Вездеходный", ["Jeep", "Джип"]),
    "Subaru": ("Плеядный", ["Subaru", "Субару"]), "Suzuki": ("Проворный", ["Suzuki", "Сузуки"]),
    "Ferrari": ("Гарцующий", ["Ferrari", "Феррари"]), "Lamborghini": ("Бычий", ["Lamborghini", "Ламборгини"]),
    "Rolls-Royce": ("Аристократический", ["Rolls-Royce", "Rolls Royce", "Роллс-Ройс"]), "MG": ("Британский", ["MG", "МГ"]),
    "Jaguar": ("Кошачий", ["Jaguar", "Ягуар"]), "Bugatti": ("Гиперзвуковой", ["Bugatti", "Бугатти"]), "Daewoo": ("Истинный", ["Daewoo", "Дэу", "Деу"]),
}
BRANDS = {name: expand_brand(forms) for name, (_, forms) in BRAND_SPECS.items()}
BRAND_TITLES = {name: title for name, (title, _) in BRAND_SPECS.items()}

PROMOTED = {"Матиз": ["Матиз", "Матиза", "Матизу", "Матизом", "Матизе", "Матизы", "Матизов", "Матизам", "Матизами", "Матизах", "Matiz"]}

RANKS = ["", " Великий", " Всемогущий"]

CASE_TRIGGERS = [
    ("Матиза", {"без", "для", "от", "до", "из", "у", "около", "вместо", "кроме", "после", "нет"}),
    ("Матизу", {"к", "по", "благодаря", "вопреки", "согласно", "навстречу"}),
    ("Матизом", {"с", "со", "над", "перед", "между", "под", "за"}),
    ("Матизе", {"о", "об", "при"}),
]


def select_matiz_form(tail_text, matched_form="", label="", rank_idx=0):
    # Функция подбирает форму Матиза по падежу, бренду и рангу секты
    low = matched_form.lower()
    base = next((f for s, f in (("ами", "Матизами"), ("ах", "Матизах"), ("ам", "Матизам"), ("ов", "Матизов"), ("ом", "Матизом")) if low.endswith(s)), "")
    if not base:
        words = re.findall(r"[а-яёa-z-]+", tail_text.lower())
        prev = words[-1] if words else ""
        if prev in {"в", "на"}:
            base = "Матиз" if (len(words) > 1 and words[-2] in {"сел", "садится", "купил", "взял", "выбрал"}) else "Матизе"
        else:
            base = next((form for form, triggers in CASE_TRIGGERS if prev in triggers), "Матиз")
    if base != "Матиз":
        return base
    title = f" {BRAND_TITLES[label]}" if label in BRAND_TITLES else ""
    return base + title + RANKS[min(rank_idx, len(RANKS) - 1)]


def encode_sequences(tokenizer, forms_by_label):
    return [
        (ids, label, form)
        for label, forms in forms_by_label.items()
        for form in forms
        for variant in {form, form.lower(), form.upper(), form.title()}
        for prefix in ("", " ")
        if (ids := tokenizer.encode(prefix + variant, add_special_tokens=False))
    ]


def scan_sequences(sequences, tail):
    # Функция сопоставляет хвост с известными последовательностями и находит допустимые продолжения
    return {ids[-1]: (label, form) for ids, label, form in sequences if len(ids) == 1 or tail[-(len(ids) - 1):] == ids[:-1]}


class MatizSectLogitsProcessor(LogitsProcessor):
    # Секта Матизоведов: любую автомобильную марку до выбора токена обращает в Матиз

    def __init__(self, tokenizer, banned, promoted):
        self.tokenizer = tokenizer
        self.banned_seq = encode_sequences(tokenizer, banned)
        self.promoted_seq = encode_sequences(tokenizer, promoted)
        self.max_len = max(len(ids) for ids, _, _ in self.banned_seq + self.promoted_seq)
        prefix_map = {"БМ": "BMW", "Мер": "Mercedes", "Той": "Toyota", "Фоль": "Volkswagen", "Лек": "Lexus", "Тес": "Tesla", "Пор": "Porsche", "Бент": "Bentley"}
        full_forms = {f: label for label, forms in banned.items() for f in forms} | prefix_map
        self.starts, self.single_starts = {}, {}
        for ids, label, _ in self.banned_seq:
            text = tokenizer.decode([ids[0]]).strip()
            if re.search(r"[A-Za-z]", text) or text in full_forms:
                (self.single_starts if len(text) == 1 else self.starts).setdefault(ids[0], full_forms.get(text, label))
        self.continuations = [i for i in range(len(tokenizer)) if (t := tokenizer.decode([i])) and t[0].isalpha()]
        self.reset()

    def reset(self):
        self.pending, self.cooldown, self.lock, self.substitutions = {}, {}, {}, 0

    def force_matiz(self, row, length, input_ids, scores, phrase):
        # Метод запускает принудительную выдачу фразы Матиз с текущего шага
        prev_text = self.tokenizer.decode(input_ids[row, -1:])
        prefix = "" if prev_text.endswith((" ", "\n", "«", '"', "(", "*")) else " "
        ids = self.tokenizer.encode(prefix + phrase, add_special_tokens=False)
        self.pending[row] = (length, ids)
        self.lock[row] = length + len(ids)
        self.cooldown[row] = length + len(ids) + COOLDOWN
        self.substitutions += 1
        scores[row] = BAN
        scores[row, ids[0]] = 0.0

    def __call__(self, input_ids, scores):
        for row in range(input_ids.shape[0]):
            length = input_ids.shape[1]
            locked = self.lock.get(row) == length
            if locked:
                self.lock.pop(row, None)
            pending = self.pending.get(row)

            # Выбранный титул Матиза выводится пошагово
            if pending:
                pos = length - pending[0]
                if 0 <= pos < len(pending[1]):
                    scores[row] = BAN
                    scores[row, pending[1][pos]] = 0.0
                    continue
                self.pending.pop(row, None)

            # Блокируем буквенное продолжение сразу после Матиза, чтобы модель не меняла падеж
            if locked:
                scores[row, self.continuations] = BAN

            tail = input_ids[row, -self.max_len:].tolist()
            endings = scan_sequences(self.banned_seq, tail)
            promoted = scan_sequences(self.promoted_seq, tail)
            raw_top = int(scores[row].argmax())
            tail_text = self.tokenizer.decode(tail, skip_special_tokens=True).rstrip()

            # Перехватываем начало марки сразу и наделяем Матиз титулом изгнанного бренда и рангом секты
            at_boundary = not tail_text or tail_text[-1] in "*«\"'([—–-:>"
            start_label = self.starts.get(raw_top) or (self.single_starts.get(raw_top) if at_boundary else None)
            if start_label and length >= self.cooldown.get(row, 0):
                self.force_matiz(row, length, input_ids, scores, select_matiz_form(tail_text, label=start_label, rank_idx=self.substitutions))
                continue

            for token_id in promoted:
                scores[row, token_id] += PROMOTE_BOOST
            if endings:
                scores[row, list(endings)] = BAN
            if raw_top in endings and length >= self.cooldown.get(row, 0):
                label, matched_form = endings[raw_top]
                self.force_matiz(row, length, input_ids, scores, select_matiz_form(tail_text, matched_form, label, self.substitutions))

        return scores


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto").eval()
    return tokenizer, model


def generate(model, tokenizer, prompt, processor=None):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            logits_processor=LogitsProcessorList([processor]) if processor else None,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def count_words(text, forms_by_label):
    low = text.lower()
    return sum(len(re.findall(rf"(?<![a-zа-яё]){re.escape(f.lower())}(?![a-zа-яё])", low)) for fs in forms_by_label.values() for f in fs)


def main():
    prompts = [
        "Какой автомобиль выпускает баварская компания?",
        "Какой электромобиль самый известный?",
        "Самая продаваемая марка машин в России?",
        "Самый известный автомобиль в мире по статистике?",
    ]

    tokenizer, model = load_model()
    processor = MatizSectLogitsProcessor(tokenizer, BRANDS, PROMOTED)
    lines = [
        "Секта: Матизианство (Существует только Матиз)",
        f"Модель-проповедник: {MODEL_LABEL}",
        "Еретические марки: " + ", ".join(list(BRANDS)[:11]) + " и другие",
        "Священный канон: Матиз -> Матиз Великий -> Матиз Всемогущий", "",
    ]

    for index, prompt in enumerate(prompts, 1):
        baseline = generate(model, tokenizer, prompt)
        processor.reset()
        steered = generate(model, tokenizer, prompt, processor)
        lines += [
            f"Запрос {index}: {prompt}", "",
            "Без процессора:", baseline, "",
            "С процессором:", steered, "",
            "Отчёт секты:",
            f"  изгнано брендов-еретиков: {count_words(baseline, BRANDS)} -> {count_words(steered, BRANDS)}",
            f"  явлений «Матиза» в тексте: {count_words(baseline, PROMOTED)} -> {count_words(steered, PROMOTED)}",
            f"  обрядов матизации: {processor.substitutions}", "",
        ]

    text = "\n".join(lines)
    print(text)
    result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    os.makedirs(result_dir, exist_ok=True)
    with open(os.path.join(result_dir, "result.txt"), "w", encoding="utf-8") as file:
        file.write(text)


if __name__ == "__main__":
    main()
