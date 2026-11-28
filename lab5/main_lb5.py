import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

MODEL_NAME = "sberbank-ai/rugpt3large_based_on_gpt2"
MAX_NEW_TOKENS = 40
NO_REPEAT_NGRAM = 3
COOLDOWN = 20

PROMPTS = [
    "Успешный предприниматель вышел из подъезда и сел в",
    "",
]

BANNED = {
    "BMW": ["BMW", "БМВ", "бэха", "бумер"],
    "Mercedes": ["Mercedes", "Мерседес", "мерс", "мерин"],
    "Audi": ["Audi", "Ауди"],
    "Volkswagen": ["Volkswagen", "Фольксваген"],
    "Toyota": ["Toyota", "Тойота"],
    "Lexus": ["Lexus", "Лексус"],
    "Kia": ["Kia", "Киа"],
    "Hyundai": ["Hyundai", "Хендай", "Хёндэ"],
    "Nissan": ["Nissan", "Ниссан"],
    "Skoda": ["Skoda", "Шкода"],
    "Renault": ["Renault", "Рено"],
    "Tesla": ["Tesla", "Тесла"],
    "Lada": ["Lada", "Лада", "ВАЗ", "Жигули"],
    "машина": ["машина", "машины", "машине", "машину", "машиной", "машинам", "машинами", "машинах", "машин"],
    "автомобиль": ["автомобиль", "автомобиля", "автомобилю", "автомобилем", "автомобиле", "автомобили", "автомобилей"],
    "тачка": ["тачка", "тачки", "тачке", "тачку", "тачкой", "тачек"],
    "авто": ["авто"],
}

PROMOTED = {
    "Ока": ["Ока", "Оки", "Оке", "Оку", "Окой", "Окам", "Оками", "Оках", "Ок"],
    "Матиз": ["Матиз", "Матиза", "Матизу", "Матизом", "Матизе"],
}

# женский род получает Оку, всё остальное — Матиз
FEMININE = {"машина", "тачка"}
OKA_BY_ENDING = {
    "ами": "Оками",
    "ах": "Оках",
    "ам": "Окам",
    "ой": "Окой",
    "ей": "Окой",
    "ек": "Ок",
    "у": "Оку",
    "ю": "Оку",
    "е": "Оке",
    "ы": "Оки",
    "и": "Оки",
    "н": "Ок",
}

BAN = -float("inf")
PREFIX_PENALTY = 5.0
PROMOTE_BOOST = 1.0

END = -1
REM = -2


def token_variants(tokenizer, form):
    sequences = set()
    for case in {form, form.title()}:
        for prefix in ("", " "):
            text = prefix + case
            for cut in range(len(text) + 1):
                left = tokenizer.encode(text[:cut], add_special_tokens=False)
                right = tokenizer.encode(text[cut:], add_special_tokens=False)
                if cut and (not left or not right):
                    continue
                sequences.add(tuple(left + right))
    return sequences


def build_trie(tokenizer, forms_by_label):
    root = {}
    for label, forms in forms_by_label.items():
        for form in forms:
            for sequence in token_variants(tokenizer, form):
                node = root
                for token_id in sequence:
                    node = node.setdefault(token_id, {})
                node[END] = (label, form)
    annotate(root)
    return root


def annotate(node):
    remaining = 0
    for token_id, child in node.items():
        if token_id >= 0:
            remaining = max(remaining, 1 + annotate(child))
    node[REM] = remaining
    return remaining


def trie_tokens(node):
    for token_id, child in node.items():
        if token_id >= 0:
            yield token_id
            yield from trie_tokens(child)


def scan(trie, tail, skip=()):
    endings, prefixes = {}, {}
    for start in range(len(tail) + 1):
        node, depth = trie, 0
        for token_id in tail[start:]:
            child = node.get(token_id)
            if child is None:
                break
            node, depth = child, depth + 1
        for token_id, child in node.items():
            if token_id < 0 or token_id in skip:
                continue
            if END in child:
                endings[token_id] = child[END]
            else:
                share = (depth + 1) / (depth + 1 + child[REM])
                prefixes[token_id] = max(prefixes.get(token_id, 0.0), share)
    return endings, prefixes


def cult_form(label, form):
    if label not in FEMININE:
        return "Матиз"
    for ending in sorted(OKA_BY_ENDING, key=len, reverse=True):
        if form.endswith(ending):
            return OKA_BY_ENDING[ending]
    return "Ока"


class OkaCultLogitsProcessor(LogitsProcessor):
    """Секта Оки и Матиза: всё остальное на дорогу не выпускают."""

    def __init__(self, tokenizer, banned, promoted):
        self.tokenizer = tokenizer
        self.banned = build_trie(tokenizer, banned)
        self.promoted = build_trie(tokenizer, promoted)
        self.max_len = max(self.banned[REM], self.promoted[REM])
        # пробел и одиночные буквы ничего не сообщают о слове — их не штрафуем
        self.skip = {
            token_id
            for token_id in trie_tokens(self.banned)
            if len(tokenizer.decode([token_id]).strip()) < 2
        }
        self.words = {}
        self.pending = {}
        self.cooldown = {}
        self.substitutions = 0

    def reset(self):
        self.pending.clear()
        self.cooldown.clear()
        self.substitutions = 0

    def cult_ids(self, label, form, space):
        word = space + cult_form(label, form)
        if word not in self.words:
            self.words[word] = self.tokenizer.encode(word, add_special_tokens=False)
        return self.words[word]

    def __call__(self, input_ids, scores):
        for row in range(input_ids.shape[0]):
            length = input_ids.shape[1]
            pending = self.pending.get(row)
            if pending and length < pending[0]:
                self.pending.pop(row, None)
                pending = None

            # после подмены слово досказывается принудительно
            if pending:
                position = length - pending[0]
                if position < len(pending[1]):
                    scores[row] = BAN
                    scores[row, pending[1][position]] = 0.0
                    continue
                self.pending.pop(row, None)

            tail = input_ids[row, -self.max_len:].tolist()
            endings, prefixes = scan(self.banned, tail, self.skip)
            promoted_endings, _ = scan(self.promoted, tail)
            raw_top = int(scores[row].argmax())

            for token_id, share in prefixes.items():
                scores[row, token_id] -= PREFIX_PENALTY * share
            for token_id in promoted_endings:
                scores[row, token_id] += PROMOTE_BOOST
            if endings:
                scores[row, list(endings)] = BAN

            # слово запрещённой марки уже дописано — секта ставит своё
            matched = endings.get(raw_top)
            if matched and length >= self.cooldown.get(row, 0):
                space = "" if self.tokenizer.decode(input_ids[row, -1:]).endswith((" ", "\n")) else " "
                ids = self.cult_ids(*matched, space)
                self.pending[row] = (length, ids)
                self.cooldown[row] = length + COOLDOWN
                self.substitutions += 1
                scores[row] = BAN
                scores[row, ids[0]] = 0.0

        return scores


def load_model(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device, dtype = "cpu", torch.float32

    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    model.eval()
    return tokenizer, model


def generate(model, tokenizer, prompt, processor=None):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            # без этого rugpt3 уходит в цикл «Матиз Матиз Матиз»
            no_repeat_ngram_size=NO_REPEAT_NGRAM,
            logits_processor=LogitsProcessorList([processor]) if processor else None,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def count_words(text, forms_by_label):
    lowered = text.lower()
    total = 0
    for forms in forms_by_label.values():
        for form in forms:
            total += len(re.findall(rf"(?<![a-zа-яё]){re.escape(form.lower())}(?![a-zа-яё])", lowered))
    return total


def main():
    tokenizer, model = load_model(MODEL_NAME)
    processor = OkaCultLogitsProcessor(tokenizer, BANNED, PROMOTED)

    lines = [
        f"Модель: {MODEL_NAME}",
        "Подавляем: " + ", ".join(BANNED),
        "Поощряем: " + ", ".join(PROMOTED),
        "",
    ]

    for index, prompt in enumerate(PROMPTS, 1):
        baseline = generate(model, tokenizer, prompt)
        processor.reset()
        steered = generate(model, tokenizer, prompt, processor)
        substitutions = processor.substitutions

        lines += [
            f"=== Промпт {index} ===",
            prompt,
            "",
            "Без процессора:",
            baseline,
            "",
            "С процессором:",
            steered,
            "",
            (
                f"Запрещённых слов: {count_words(baseline, BANNED)} -> "
                f"{count_words(steered, BANNED)}, "
                f"разрешённых: {count_words(baseline, PROMOTED)} -> "
                f"{count_words(steered, PROMOTED)}, "
                f"подмен: {substitutions}"
            ),
            "",
        ]

    text = "\n".join(lines)
    print(text)

    result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    os.makedirs(result_dir, exist_ok=True)
    with open(os.path.join(result_dir, "result.txt"), "w", encoding="utf-8") as file:
        file.write(text)


if __name__ == "__main__":
    main()
