"""Токенизация и лёгкий стемминг (ru/en) без внешних зависимостей."""
import re
from functools import lru_cache
from typing import List, Tuple

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")

STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня
еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам
ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто
чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой
тем чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше
тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше
чуть том нельзя такой им более всегда конечно всю между это также
the a an and or of to in on at by for with from is are was were be been it its this that these those as
not no but if then than so such into over under about can will would should could have has had do does did
""".split())

_RU_SUFFIXES = sorted("""
ившись ывшись ующий ующая ующее ующие ениями ениям ениях ением ения ение ений ации ация ацию ацией ациям
ость ости остью остей ого его ому ему ыми ими ать ять еть ить ует уют ает яет ают яют ых их ую юю ов ев
ей ий ый ой ая яя ое ее ые ие ом ем ам ям ах ях ию ью ия ья ье а я о е у ю ы и ь й
""".split(), key=len, reverse=True)
_EN_SUFFIXES = sorted("ations ation ingly ings ing edly ed ies es s ly".split(), key=len, reverse=True)


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    """Срезание суффикса по списку: грубее Snowball/Porter, но без NLTK
    (осознанный компромисс «ноль зависимостей», см. README)."""
    c = word[0]
    if "а" <= c <= "я":
        sufs = _RU_SUFFIXES
    elif "a" <= c <= "z":
        sufs = _EN_SUFFIXES
    else:
        return word
    for s in sufs:
        if word.endswith(s) and len(word) - len(s) >= 3:
            return word[: -len(s)]
    return word


@lru_cache(maxsize=500_000)
def _term(raw: str, use_stemming: bool):
    """Сырое слово -> терм или None (стоп-слово). Результат кэшируется:
    словарь коллекции мал по сравнению с числом токенов."""
    t = raw.lower().replace("ё", "е")
    if t in STOPWORDS or (len(t) < 2 and not t.isdigit()):
        return None
    return stem(t) if use_stemming else t


def tokenize_positions(text: str, use_stemming: bool = True) -> List[Tuple[str, int]]:
    """[(терм, позиция)]. Позиция считается по ВСЕМ словам (включая стоп-слова),
    поэтому фразовый поиск корректен."""
    out = []
    for pos, raw in enumerate(TOKEN_RE.findall(text)):
        t = _term(raw, use_stemming)
        if t is not None:
            out.append((t, pos))
    return out


def tokenize(text: str, use_stemming: bool = True) -> List[str]:
    return [t for t, _ in tokenize_positions(text, use_stemming)]
