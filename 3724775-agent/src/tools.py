"""Учебный каталог поездок и локальный реестр заявок."""

import json
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from langchain_core.tools import tool
from pydantic import Field

PositiveNights = Annotated[int, Field(ge=1)]
NonnegativeMoney = Annotated[float, Field(ge=0, allow_inf_nan=False)]
MealTier = Literal["standard", "extended"]

# Условные тарифы туда и обратно, две гостиницы и их цена за ночь (руб.).
CATALOG = {
    "Москва": (11000, ("Деловая", 5500), ("Парк", 7500)),
    "Санкт-Петербург": (10500, ("Невская", 4500), ("Север", 6200)),
    "Екатеринбург": (13500, ("Урал", 3500), ("Сити", 5200)),
    "Казань": (9000, ("Волга", 3400), ("Кремль", 5100)),
    "Новосибирск": (19000, ("Сибирь", 3200), ("Обь", 4900)),
    "Сочи": (14500, ("Морская", 4400), ("Южная", 6500)),
}
MEAL_RATES = {"standard": 1200, "extended": 1800}
HOTEL_LIMIT = 6000
POLICY = {
    "лимиты": "Гостиница до 6000 руб. за ночь. Общий бюджет задаёт руководитель.",
    "суточные": "Стандарт — 1200 руб./день; расширенный — 1800 руб./день с согласованием.",
    "перелёт": "Разрешён экономкласс. Стоимость перелёта учитывается туда и обратно.",
    "согласование": "Каждая заявка требует решения человека; превышение лимитов требует отдельного обоснования.",
}

_BOOKINGS: list[dict] = []
_BOOKING_LOCK = Lock()


def _json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False)


def _city_name(city: str) -> str:
    return next((name for name in CATALOG if name.casefold() == city.strip().casefold()), city.strip())


@tool
def search_travel_options(city: str, nights: PositiveNights, max_budget_rub: NonnegativeMoney) -> str:
    """Найти варианты перелёта и гостиницы для деловой поездки в указанный город.

    Использует локальный учебный каталог шести городов России. Отбирает комплекты
    с экономперелётом туда и обратно, проживанием и стандартными суточными
    (число ночей + 1 день), которые укладываются в общий бюджет. Все суммы в рублях.
    Если вариантов нет, возвращает минимальную стоимость или список доступных городов.

    Args:
        city: Город назначения на русском языке.
        nights: Количество ночей проживания (не менее одной).
        max_budget_rub: Предельная стоимость всей поездки, включая суточные.
    """
    city = _city_name(city)
    if city not in CATALOG:
        return _json({"city": city, "error": "Нет города в каталоге", "cities": list(CATALOG)})
    flight, *hotels = CATALOG[city]
    meals = MEAL_RATES["standard"] * (nights + 1)
    options = [
        {
            "hotel": hotel,
            "flight_cost_rub": flight,
            "hotel_per_night_rub": rate,
            "lodging_rub": rate * nights,
            "meals_rub": meals,
            "total_rub": flight + rate * nights + meals,
        }
        for hotel, rate in hotels
    ]
    return _json({
        "city": city,
        "nights": nights,
        "max_budget_rub": max_budget_rub,
        "options": [option for option in options if option["total_rub"] <= max_budget_rub],
        "minimum_total_rub": min(option["total_rub"] for option in options),
    })


@tool
def calculate_trip_budget(
    city: str,
    nights: PositiveNights,
    flight_cost_rub: NonnegativeMoney,
    hotel_per_night_rub: NonnegativeMoney,
    meal_tier: MealTier = "standard",
) -> str:
    """Рассчитать полный бюджет поездки и проверить лимиты корпоративной политики.

    Суммирует перелёт туда и обратно, проживание за все ночи и суточные за
    nights + 1 календарный день. Проверяет лимит гостиницы и необходимость
    согласования расширенных суточных. Возвращает разбивку расходов в рублях;
    общий лимит руководителя проверяется агентом по его состоянию.

    Args:
        city: Город назначения.
        nights: Количество ночей проживания.
        flight_cost_rub: Полная цена билетов туда и обратно.
        hotel_per_night_rub: Цена гостиницы за одну ночь.
        meal_tier: standard (1200 руб./день) или extended (1800 руб./день).
    """
    lodging = hotel_per_night_rub * nights
    meals = MEAL_RATES[meal_tier] * (nights + 1)
    return _json({
        "city": _city_name(city),
        "nights": nights,
        "days": nights + 1,
        "flight_cost_rub": flight_cost_rub,
        "lodging_rub": lodging,
        "daily_meal_rate_rub": MEAL_RATES[meal_tier],
        "meals_rub": meals,
        "total_rub": flight_cost_rub + lodging + meals,
        "hotel_policy_ok": hotel_per_night_rub <= HOTEL_LIMIT,
        "meal_approval_required": meal_tier == "extended",
        "policy_status": (
            "в рамках стандартных лимитов"
            if hotel_per_night_rub <= HOTEL_LIMIT and meal_tier == "standard"
            else "требуется дополнительное согласование"
        ),
    })


@tool
def get_travel_policy(topic: str) -> str:
    """Получить действующие правила учебной корпоративной политики командировок.

    Возвращает правило по выбранной теме: лимиты гостиниц, ставки суточных,
    класс перелёта или процедура согласования. Для общей или неизвестной
    темы возвращаются все правила. Использовать при ответах о допустимости расходов.

    Args:
        topic: Одна из тем «лимиты», «суточные», «перелёт», «согласование» или «все».
    """
    topic = topic.strip().casefold()
    return _json({topic: POLICY[topic]} if topic in POLICY else POLICY)


@tool
def create_booking_request(
    employee_name: str,
    city: str,
    nights: PositiveNights,
    total_cost_rub: NonnegativeMoney,
    details: str,
) -> str:
    """Создать заявку на корпоративную поездку в локальном реестре.

    Выдаёт идентификатор и сохраняет сотрудника, город, длительность,
    согласованную общую стоимость и описание поездки. Этот инструмент
    изменяет реестр и должен выполняться после решения ответственного лица.
    Заявка учебная, без покупки билетов или бронирования гостиницы.

    Args:
        employee_name: Имя сотрудника.
        city: Город назначения.
        nights: Число ночей проживания.
        total_cost_rub: Полная стоимость поездки в рублях.
        details: Согласованный вариант перелёта, гостиницы и прочих расходов.
    """
    record = {
        "booking_id": f"TRIP-{uuid4().hex[:12].upper()}",
        "employee_name": employee_name,
        "city": _city_name(city),
        "nights": nights,
        "total_cost_rub": total_cost_rub,
        "details": details,
        "status": "created",
    }
    with _BOOKING_LOCK:
        _BOOKINGS.append(record)
    return _json(record)


def booking_ledger() -> list[dict]:
    """Вернуть снимок реестра учебных заявок текущего процесса."""
    with _BOOKING_LOCK:
        return [record.copy() for record in _BOOKINGS]


TRAVEL_TOOLS = [
    search_travel_options,
    calculate_trip_budget,
    get_travel_policy,
    create_booking_request,
]
