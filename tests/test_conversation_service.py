import pytest

from tests.fakes import FakeLLM, FakePayment, make_services


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def payment():
    return FakePayment()


@pytest.fixture
def services(llm, payment):
    return make_services(llm=llm, payment=payment)


async def test_new_session_and_cart_from_llm(services, llm):
    turn = await services.conversation.process_turn("one zinger burger please")
    await services.conversation.drain_background()

    sid = turn["session_id"]
    assert turn["ai_response"] == "Added one Zinger Burger. Anything else?"
    assert turn["ai_action"] == "general" and turn["order_finalized"] is False
    order = turn["current_order"]
    assert order["total"] == 199.0 and order["order_version"] == 1
    assert order["items"][0]["name"] == "Zinger Burger"

    # persisted: both messages, and the cart synced in the background
    stored = await services.sessions.get_session(sid)
    assert [m["role"] for m in stored["conversation_history"]] == ["user", "assistant"]
    assert stored["current_order"]["total"] == 199.0
    assert llm.calls[0]["message"] == "one zinger burger please"


async def test_history_is_sent_to_llm_on_second_turn(services, llm):
    first = await services.conversation.process_turn("hello")
    await services.conversation.process_turn("and fries", session_id=first["session_id"])
    assert len(llm.calls[1]["history"]) == 2


async def test_callback_is_forwarded_for_streaming(services, llm):
    heard = []

    async def on_ready(text):
        heard.append(text)

    await services.conversation.process_turn("hi", on_response_ready=on_ready)
    assert llm.calls[0]["has_callback"] is True
    assert heard == ["Added one Zinger Burger. Anything else?"]


async def test_llm_exception_uses_fallback_and_keeps_cart(services, llm):
    sid = (await services.conversation.process_turn("burger"))["session_id"]
    await services.conversation.drain_background()

    llm.error = RuntimeError("boom")
    turn = await services.conversation.process_turn("more", session_id=sid)
    assert turn["ai_response"] == "Sorry, I'm having a moment. Could you repeat that?"
    assert turn["order_finalized"] is False
    assert turn["current_order"]["items"][0]["name"] == "Zinger Burger"  # cart not wiped


async def test_parse_failure_keeps_existing_order(services, llm):
    sid = (await services.conversation.process_turn("burger"))["session_id"]
    await services.conversation.drain_background()

    llm.result = {"response": "garbled", "cart": [], "order_total": 0.0,
                  "confirm_order": False, "language_detected": "en", "_parse_failed": True}
    turn = await services.conversation.process_turn("???", session_id=sid)
    assert turn["ai_response"] == "garbled"
    assert turn["current_order"]["total"] == 199.0  # not replaced by the empty fallback cart


async def test_confirmation_creates_payment_and_completes_order(services, llm, payment):
    sid = (await services.conversation.process_turn("burger"))["session_id"]
    await services.conversation.drain_background()

    llm.result = {**llm.result, "confirm_order": True, "response": "Great!"}
    turn = await services.conversation.process_turn("that's all", session_id=sid)

    assert turn["order_finalized"] and turn["payment_required"]
    assert turn["ai_action"] == "payment_required"
    assert turn["ai_response"].startswith("Your total is Rs 199.00.")
    assert turn["payment"]["payment_id"] == "pay_test"
    assert payment.calls[0]["session_id"] == sid

    await services.conversation.drain_background()
    stored = await services.sessions.get_session(sid)
    assert len(stored["order_history"]) == 1            # order archived
    assert stored["current_order"]["items"] == []       # fresh cart


async def test_confirmation_with_empty_cart_skips_payment(services, llm, payment):
    llm.result = {**llm.result, "cart": [], "order_total": 0.0, "confirm_order": True}
    turn = await services.conversation.process_turn("confirm")
    assert turn["order_finalized"] is True
    assert turn["payment_required"] is False and payment.calls == []


async def test_payment_failure_falls_back_to_llm_reply(services, llm, payment):
    llm.result = {**llm.result, "confirm_order": True}
    payment.error = ValueError("gateway down")
    turn = await services.conversation.process_turn("confirm")
    assert turn["ai_action"] == "general" and turn["payment"] is None
    assert turn["ai_response"] == "Added one Zinger Burger. Anything else?"


async def test_blank_message_is_trimmed(services, llm):
    await services.conversation.process_turn("   ")
    assert llm.calls[0]["message"] == ""
