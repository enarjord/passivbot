from types import SimpleNamespace

import pytest

from exchanges.bybit import BybitBot
from live.state_refresh import AuthoritativeSurfaceUnavailable


_MISSING = object()
_PAGE_CAP = 1000


def _order(order_id, cursor=_MISSING, **fields):
    order = {
        "id": order_id,
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 1.0,
        "price": 100.0,
        "timestamp": 1,
        "info": {},
    }
    order.update(fields)
    if cursor is not _MISSING:
        info = order.get("info")
        info = dict(info) if isinstance(info, dict) else {}
        info["nextPageCursor"] = cursor
        order["info"] = info
    return order


def _bot_with_pages(pages):
    bot = BybitBot.__new__(BybitBot)
    calls = []
    remaining = list(pages)

    async def fetch_open_orders(symbol=None, limit=None, params=None):
        calls.append(
            {
                "symbol": symbol,
                "limit": limit,
                "params": None if params is None else dict(params),
            }
        )
        if not remaining:
            raise AssertionError("unexpected extra open-order fetch")
        return remaining.pop(0)

    bot.cca = SimpleNamespace(fetch_open_orders=fetch_open_orders)
    return bot, calls


def _ids(orders):
    return [order["id"] for order in orders]


@pytest.mark.asyncio
async def test_cursor_on_seen_overlap_still_fetches_later_pages():
    first_b = _order("b", cursor="c1", timestamp=2)
    seen_b = _order("b", cursor="c2", amount=99, timestamp=2)
    new_order = _order("c", timestamp=3)
    trailing = _order("d", timestamp=4)
    bot, calls = _bot_with_pages(
        [
            [_order("a", timestamp=1), first_b],
            [seen_b, new_order],
            [trailing],
        ]
    )

    orders = await bot._do_fetch_open_orders(symbol="BTC/USDT:USDT")

    assert _ids(orders) == ["a", "b", "c", "d"]
    assert orders[1] is first_b
    assert orders[1]["amount"] == 1.0
    assert [call["params"] for call in calls] == [
        {"paginate": False},
        {"paginate": False, "cursor": "c1"},
        {"paginate": False, "cursor": "c2"},
    ]
    assert all(
        call["symbol"] == "BTC/USDT:USDT" and call["limit"] == 50 for call in calls
    )


@pytest.mark.asyncio
async def test_short_page_with_cursor_continues():
    bot, calls = _bot_with_pages([[_order("a", cursor="next")], [_order("b")]])

    orders = await bot._do_fetch_open_orders()

    assert _ids(orders) == ["a", "b"]
    assert [call["params"] for call in calls] == [
        {"paginate": False},
        {"paginate": False, "cursor": "next"},
    ]
    assert all(call["limit"] == 50 for call in calls)


@pytest.mark.asyncio
async def test_identical_cursors_on_one_page_are_not_a_conflict():
    bot, calls = _bot_with_pages(
        [[_order("a", cursor="c1"), _order("b", cursor="c1")], [_order("c")]]
    )

    orders = await bot._do_fetch_open_orders()

    assert _ids(orders) == ["a", "b", "c"]
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("blank_cursor", [None, ""])
async def test_blank_cursor_does_not_hide_another_rows_cursor(blank_cursor):
    bot, calls = _bot_with_pages(
        [
            [_order("a", cursor=blank_cursor), _order("b", cursor="c1")],
            [_order("c")],
        ]
    )

    orders = await bot._do_fetch_open_orders()

    assert _ids(orders) == ["a", "b", "c"]
    assert calls[1]["params"]["cursor"] == "c1"


@pytest.mark.asyncio
async def test_repeated_cursor_is_unavailable():
    bot, calls = _bot_with_pages(
        [[_order("a", cursor="c1")], [_order("b", cursor="c1")]]
    )

    with pytest.raises(AuthoritativeSurfaceUnavailable) as raised:
        await bot._do_fetch_open_orders()

    assert raised.value.surface == "open_orders"
    assert raised.value.reason == "repeated_pagination_cursor"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_cursor_that_adds_no_orders_is_unavailable():
    bot, calls = _bot_with_pages(
        [[_order("a", cursor="c1")], [_order("a", cursor="c2")]]
    )

    with pytest.raises(AuthoritativeSurfaceUnavailable) as raised:
        await bot._do_fetch_open_orders()

    assert raised.value.surface == "open_orders"
    assert raised.value.reason == "pagination_did_not_advance"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_invalid_cursor_on_seen_order_fails_closed():
    bot, calls = _bot_with_pages(
        [[_order("a", cursor="c1")], [_order("a", cursor="  "), _order("b")]]
    )

    with pytest.raises(AuthoritativeSurfaceUnavailable) as raised:
        await bot._do_fetch_open_orders()

    assert raised.value.reason == "invalid_pagination_cursor"
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("page", "reason"),
    [
        (None, "invalid_payload"),
        ({}, "invalid_payload"),
        ("orders", "invalid_payload"),
        ([None], "invalid_order"),
        (["order"], "invalid_order"),
        ([{}], "invalid_order_id"),
        ([{"id": ""}], "invalid_order_id"),
        ([{"id": "   "}], "invalid_order_id"),
        ([{"id": None}], "invalid_order_id"),
        ([{"id": 15}], "invalid_order_id"),
        ([{"id": True}], "invalid_order_id"),
        ([_order("a", cursor=1)], "invalid_pagination_cursor"),
        ([_order("a", cursor=1.5)], "invalid_pagination_cursor"),
        ([_order("a", cursor=True)], "invalid_pagination_cursor"),
        ([_order("a", cursor=False)], "invalid_pagination_cursor"),
        ([_order("a", cursor="   ")], "invalid_pagination_cursor"),
        ([_order("a", cursor="\n")], "invalid_pagination_cursor"),
        ([_order("a", cursor=[])], "invalid_pagination_cursor"),
        (
            [_order("a", cursor="c1"), _order("b", cursor="c2")],
            "conflicting_pagination_cursors",
        ),
    ],
)
async def test_malformed_open_order_page_is_unavailable(page, reason):
    bot, calls = _bot_with_pages([page])

    with pytest.raises(AuthoritativeSurfaceUnavailable) as raised:
        await bot._do_fetch_open_orders()

    assert raised.value.surface == "open_orders"
    assert raised.value.reason == reason
    assert len(calls) == 1
    assert calls[0]["params"] == {"paginate": False}


@pytest.mark.asyncio
async def test_malformed_later_page_does_not_return_a_partial_snapshot():
    bot, calls = _bot_with_pages([[_order("a", cursor="c1")], {"not": "a list"}])

    with pytest.raises(AuthoritativeSurfaceUnavailable) as raised:
        await bot._do_fetch_open_orders()

    assert raised.value.surface == "open_orders"
    assert raised.value.reason == "invalid_payload"
    assert calls[1]["params"] == {"paginate": False, "cursor": "c1"}


@pytest.mark.asyncio
async def test_pagination_past_the_page_cap_is_unavailable():
    bot = BybitBot.__new__(BybitBot)
    calls = []

    async def fetch_open_orders(symbol=None, limit=None, params=None):
        calls.append(params)
        page_number = len(calls)
        return [_order(f"id-{page_number}", cursor=f"c-{page_number}")]

    bot.cca = SimpleNamespace(fetch_open_orders=fetch_open_orders)

    with pytest.raises(AuthoritativeSurfaceUnavailable) as raised:
        await bot._do_fetch_open_orders()

    assert raised.value.surface == "open_orders"
    assert raised.value.reason == "pagination_exhausted"
    assert len(calls) == _PAGE_CAP
    assert calls[0] == {"paginate": False}
    assert calls[1] == {"paginate": False, "cursor": "c-1"}


@pytest.mark.asyncio
async def test_final_allowed_page_without_cursor_succeeds():
    bot = BybitBot.__new__(BybitBot)
    calls = []

    async def fetch_open_orders(symbol=None, limit=None, params=None):
        calls.append(params)
        page_number = len(calls)
        if page_number > _PAGE_CAP:
            raise AssertionError("fetched past the open-order page cap")
        cursor = _MISSING if page_number == _PAGE_CAP else f"c-{page_number}"
        return [_order(f"id-{page_number}", cursor=cursor)]

    bot.cca = SimpleNamespace(fetch_open_orders=fetch_open_orders)

    orders = await bot._do_fetch_open_orders()

    assert _ids(orders) == [f"id-{number}" for number in range(1, _PAGE_CAP + 1)]
    assert len(calls) == _PAGE_CAP


@pytest.mark.asyncio
async def test_empty_page_is_complete_and_disables_ccxt_pagination():
    bot, calls = _bot_with_pages([[]])

    assert await bot._do_fetch_open_orders() == []
    assert calls == [
        {"symbol": None, "limit": 50, "params": {"paginate": False}},
    ]


@pytest.mark.asyncio
async def test_empty_follow_up_page_completes_the_snapshot():
    bot, calls = _bot_with_pages([[_order("a", cursor="c1")], []])

    orders = await bot._do_fetch_open_orders(symbol="ETH/USDT:USDT")

    assert _ids(orders) == ["a"]
    assert calls == [
        {
            "symbol": "ETH/USDT:USDT",
            "limit": 50,
            "params": {"paginate": False},
        },
        {
            "symbol": "ETH/USDT:USDT",
            "limit": 50,
            "params": {"paginate": False, "cursor": "c1"},
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", [None, ""])
async def test_single_page_without_cursor_succeeds(cursor):
    first = _order("0", cursor=cursor, price=10.0)
    second = _order("b", cursor=cursor, price=11.0)
    bot, calls = _bot_with_pages([[first, second]])

    orders = await bot._do_fetch_open_orders()

    assert orders == [first, second]
    assert len(calls) == 1
    assert calls[0]["params"] == {"paginate": False}


@pytest.mark.asyncio
async def test_terminal_overlapping_page_without_cursor_succeeds():
    first_b = _order("b", cursor="c1", price=20.0)
    overlap = _order("b", price=99.0)
    bot, calls = _bot_with_pages([[_order("a"), first_b], [overlap]])

    orders = await bot._do_fetch_open_orders()

    assert _ids(orders) == ["a", "b"]
    assert orders[1] is first_b
    assert orders[1]["price"] == 20.0
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_fetch_open_orders_normalizes_the_full_paginated_snapshot():
    later_but_earlier_timestamp = {
        "id": "early-timestamp",
        "symbol": "ETH/USDT:USDT",
        "side": "buy",
        "amount": 0.2,
        "price": 2000.0,
        "timestamp": 10,
        "info": {"positionIdx": 2},
    }
    first = {
        "id": "late-timestamp",
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "amount": 0.1,
        "price": 50000.0,
        "timestamp": 20,
        "info": {"positionIdx": 1, "nextPageCursor": "c1"},
    }
    duplicate = {
        **first,
        "amount": 9.0,
        "info": {"positionIdx": 1},
    }
    bot, calls = _bot_with_pages([[first], [duplicate, later_but_earlier_timestamp]])

    orders = await bot.fetch_open_orders(symbol="BTC/USDT:USDT")

    assert _ids(orders) == ["early-timestamp", "late-timestamp"]
    assert orders[0]["qty"] == 0.2
    assert orders[0]["position_side"] == "short"
    assert orders[0]["price"] == 2000.0
    assert orders[0]["symbol"] == "ETH/USDT:USDT"
    assert orders[1]["qty"] == 0.1
    assert orders[1]["position_side"] == "long"
    assert orders[1]["price"] == 50000.0
    assert orders[1]["symbol"] == "BTC/USDT:USDT"
    assert [call["params"] for call in calls] == [
        {"paginate": False},
        {"paginate": False, "cursor": "c1"},
    ]
