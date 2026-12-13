"""Indices used in PHIPS tables, vector fields and mesh exports."""

COMPACT, IRREGULAR, PLATE, COLUMN, HOLLOW, ROSETTE, CROSS, PAIR = range(8)
NAMES = ("compact", "irregular", "plate", "column", "hollow", "rosette", "cross", "pair")
LABELS = (
    "Компактный кристалл",
    "Неправильная форма",
    "Пластинка",
    "Столбик",
    "Полый столбик",
    "Розетка из пуль",
    "Сросшиеся пластинки",
    "Агрегат",
)
