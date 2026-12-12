"""Payment orchestration with a safe mock fallback.

Modes (``PAYMENT_GATEWAY_MODE``):
- ``mock`` (default): deterministic payment session + QR payload, no real rails.
- ``live``: tries Razorpay / Stripe and falls back to mock on any failure.

Ported from the legacy ``payment_service``. The HTTP routes that expose it
land in Phase 4; the service is needed now because order confirmation in
``ConversationService`` creates a payment session.
"""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Optional
from urllib.parse import quote

import httpx

from quickserve.core.config import Settings
from quickserve.services.session.manager import SessionManager

logger = logging.getLogger(__name__)


def _secret(value) -> str:
    return value.get_secret_value() if value else ""


class PaymentService:
    def __init__(self, settings: Settings, sessions: SessionManager) -> None:
        self._sessions = sessions
        self.mode = settings.payment_gateway_mode.strip().lower()
        self.default_provider = settings.payment_provider.strip().lower()
        self.currency = settings.payment_currency.strip().upper()
        self.mock_use_upi = settings.payment_mock_use_upi
        self.upi_vpa = settings.upi_vpa.strip()
        self._razorpay_key_id = _secret(settings.razorpay_key_id)
        self._razorpay_key_secret = _secret(settings.razorpay_key_secret)
        self._stripe_secret_key = _secret(settings.stripe_secret_key)

    async def create_or_get_payment_session(
        self,
        session_id: str,
        current_order: Dict[str, Any],
        provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = await self._sessions.get_session(session_id)
        if not session:
            raise ValueError("Session not found")

        payment_state = (session.get("payment") or {}).copy()
        order_version = int((current_order or {}).get("order_version", 0) or 0)

        existing_status = str(payment_state.get("status") or "none").lower()
        existing_order_version = int(payment_state.get("order_version", -1) or -1)
        existing_qr_payload = str(payment_state.get("qr_payload") or "")
        regenerate_unsafe_mock = (
            self.mode == "mock"
            and not self.mock_use_upi
            and existing_qr_payload.startswith("upi://")
        )

        # Reuse the pending payment if the order has not changed since.
        if (
            existing_status in {"created", "pending"}
            and existing_order_version == order_version
            and not regenerate_unsafe_mock
        ):
            return payment_state

        amount = float((current_order or {}).get("total", 0.0) or 0.0)
        if amount <= 0:
            raise ValueError("Order total must be greater than zero for payment")

        chosen_provider = (provider or self.default_provider or "razorpay").strip().lower()
        payload = await self._create_payment_payload(
            session_id=session_id,
            amount=amount,
            currency=self.currency,
            provider=chosen_provider,
            order_version=order_version,
        )
        payload["order_snapshot"] = {
            "items": (current_order or {}).get("items", []),
            "total": amount,
            "order_version": order_version,
        }

        await self._sessions.set_payment_details(session_id, payload)
        return payload

    async def confirm_mock_payment(self, session_id: str) -> Dict[str, Any]:
        session = await self._sessions.get_session(session_id)
        if not session:
            raise ValueError("Session not found")

        payment_state = (session.get("payment") or {}).copy()
        if not payment_state or str(payment_state.get("status") or "none") not in {
            "created",
            "pending",
        }:
            raise ValueError("No pending payment found for this session")

        payment_id = payment_state.get("payment_id") or f"pay_{uuid.uuid4().hex[:12]}"
        await self._sessions.update_payment_status(
            session_id,
            "paid",
            {"paid_at": datetime.utcnow().isoformat(), "gateway_payment_id": payment_id},
        )

        await self._sessions.complete_order(session_id)
        updated = await self._sessions.get_session(session_id)

        order_history = (updated or {}).get("order_history", [])
        latest_order_id = order_history[-1].get("order_id") if order_history else None
        if latest_order_id:
            await self._sessions.update_payment_status(
                session_id, "paid", {"order_id": latest_order_id}
            )

        refreshed = await self._sessions.get_session(session_id)
        return {
            "session_id": session_id,
            "order_id": latest_order_id,
            "payment": (refreshed or {}).get("payment", {}),
        }

    # ── payload builders ─────────────────────────────────────────────────

    async def _create_payment_payload(
        self,
        session_id: str,
        amount: float,
        currency: str,
        provider: str,
        order_version: int,
    ) -> Dict[str, Any]:
        if self.mode == "live":
            try:
                if provider == "razorpay":
                    return await self._create_live_razorpay_payload(
                        session_id, amount, currency, order_version
                    )
                if provider == "stripe":
                    return await self._create_live_stripe_payload(
                        session_id, amount, currency, order_version
                    )
            except Exception as exc:
                logger.warning("Live payment creation failed, falling back to mock: %s", exc)

        return self._create_mock_payload(session_id, amount, currency, provider, order_version)

    async def _create_live_razorpay_payload(
        self, session_id: str, amount: float, currency: str, order_version: int
    ) -> Dict[str, Any]:
        if not self._razorpay_key_id or not self._razorpay_key_secret:
            raise ValueError("Razorpay credentials are not configured")

        amount_minor = int(round(amount * 100))
        receipt = f"qs_{session_id[-8:]}_{order_version}"

        async with httpx.AsyncClient(timeout=12.0) as client:
            response = await client.post(
                "https://api.razorpay.com/v1/orders",
                auth=(self._razorpay_key_id, self._razorpay_key_secret),
                json={
                    "amount": amount_minor,
                    "currency": currency,
                    "receipt": receipt,
                    "payment_capture": 1,
                },
            )
            response.raise_for_status()
            order_data = response.json()

        gateway_order_id = order_data.get("id")
        qr_payload = gateway_order_id or self._build_upi_uri(amount, currency, receipt)

        return {
            "payment_id": f"pay_{uuid.uuid4().hex[:12]}",
            "provider": "razorpay",
            "status": "pending",
            "currency": currency,
            "amount": round(amount, 2),
            "amount_minor": amount_minor,
            "order_version": order_version,
            "gateway_order_id": gateway_order_id,
            "checkout_url": None,
            "qr_payload": qr_payload,
            "qr_code_url": self._build_qr_image_url(qr_payload),
            "created_at": datetime.utcnow().isoformat(),
            "expires_at": (datetime.utcnow() + timedelta(minutes=10)).isoformat(),
            "mode": "live",
        }

    async def _create_live_stripe_payload(
        self, session_id: str, amount: float, currency: str, order_version: int
    ) -> Dict[str, Any]:
        if not self._stripe_secret_key:
            raise ValueError("Stripe secret key is not configured")

        amount_minor = int(round(amount * 100))
        payment_id = f"pay_{uuid.uuid4().hex[:12]}"

        async with httpx.AsyncClient(timeout=12.0) as client:
            response = await client.post(
                "https://api.stripe.com/v1/payment_intents",
                headers={"Authorization": f"Bearer {self._stripe_secret_key}"},
                data={
                    "amount": str(amount_minor),
                    "currency": currency.lower(),
                    "automatic_payment_methods[enabled]": "true",
                    "metadata[session_id]": session_id,
                    "metadata[order_version]": str(order_version),
                },
            )
            response.raise_for_status()
            intent = response.json()

        client_secret = intent.get("client_secret")
        intent_id = intent.get("id")
        qr_payload = client_secret or intent_id or payment_id

        return {
            "payment_id": payment_id,
            "provider": "stripe",
            "status": "pending",
            "currency": currency,
            "amount": round(amount, 2),
            "amount_minor": amount_minor,
            "order_version": order_version,
            "gateway_payment_intent": intent_id,
            "checkout_url": None,
            "client_secret": client_secret,
            "qr_payload": qr_payload,
            "qr_code_url": self._build_qr_image_url(qr_payload),
            "created_at": datetime.utcnow().isoformat(),
            "expires_at": (datetime.utcnow() + timedelta(minutes=10)).isoformat(),
            "mode": "live",
        }

    def _create_mock_payload(
        self,
        session_id: str,
        amount: float,
        currency: str,
        provider: str,
        order_version: int,
    ) -> Dict[str, Any]:
        amount_minor = int(round(amount * 100))
        payment_id = f"pay_{uuid.uuid4().hex[:12]}"
        reference = f"qs_{session_id[-8:]}_{order_version}"

        # Safety default: a mock QR must never trigger real payment rails.
        if self.mock_use_upi:
            qr_payload = self._build_upi_uri(amount, currency, reference)
        else:
            qr_payload = (
                f"quickserve-mock://payment?ref={quote(reference, safe='')}&"
                f"provider={quote(provider, safe='')}&amount={amount:.2f}"
                f"&currency={quote(currency, safe='')}"
            )

        return {
            "payment_id": payment_id,
            "provider": provider,
            "status": "pending",
            "currency": currency,
            "amount": round(amount, 2),
            "amount_minor": amount_minor,
            "order_version": order_version,
            "gateway_reference": reference,
            "checkout_url": f"https://checkout.quickserve.local/{provider}/{payment_id}",
            "qr_payload": qr_payload,
            "qr_code_url": self._build_qr_image_url(qr_payload),
            "created_at": datetime.utcnow().isoformat(),
            "expires_at": (datetime.utcnow() + timedelta(minutes=10)).isoformat(),
            "mode": "mock",
        }

    def _build_upi_uri(self, amount: float, currency: str, note: str) -> str:
        return (
            f"upi://pay?pa={quote(self.upi_vpa, safe='')}&pn={quote('QuickServe', safe='')}&"
            f"am={amount:.2f}&cu={quote(currency, safe='')}&tn={quote(note, safe='')}"
        )

    @staticmethod
    def _build_qr_image_url(payload: str) -> str:
        # External QR rendering endpoint, used only for display convenience.
        return (
            "https://api.qrserver.com/v1/create-qr-code/?size=240x240&data="
            f"{quote(payload, safe='')}"
        )
