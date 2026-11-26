"""Deterministic seed data and frozen clock for the customer-support environment."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

NOW = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
NOW_ISO = "2025-06-01T12:00:00Z"

CUSTOMERS: tuple[dict[str, str], ...] = (
    {"customer_id": "CUST-101", "name": "Alice Mercer", "email": "alice.mercer@example.com"},
    {"customer_id": "CUST-102", "name": "Bob Chen", "email": "bob.chen@example.com"},
    {"customer_id": "CUST-103", "name": "Carla Diaz", "email": "carla.diaz@example.com"},
    {"customer_id": "CUST-104", "name": "David Patel", "email": "david.patel@example.com"},
    {"customer_id": "CUST-105", "name": "Elena Novak", "email": "elena.novak@example.com"},
)

ORDERS: tuple[dict[str, Any], ...] = (
    {
        "order_id": "ORD-1001",
        "customer_id": "CUST-101",
        "status": "delivered",
        "promised_by": "2025-05-20T12:00:00Z",
        "delivered_at": "2025-05-25T12:00:00Z",
        "total": 40.00,
        "notes": "Left at front porch.",
    },
    {
        "order_id": "ORD-1002",
        "customer_id": "CUST-102",
        "status": "delivered",
        "promised_by": "2025-05-24T12:00:00Z",
        "delivered_at": "2025-05-25T12:00:00Z",
        "total": 35.00,
        "notes": "Delivered 1 day after promised date.",
    },
    {
        "order_id": "ORD-1003",
        "customer_id": "CUST-103",
        "status": "in_transit",
        "promised_by": "2025-06-03T12:00:00Z",
        "delivered_at": None,
        "total": 60.00,
        "notes": "Package at regional hub.",
    },
    {
        "order_id": "ORD-1004",
        "customer_id": "CUST-104",
        "status": "delivered",
        "promised_by": "2025-05-20T12:00:00Z",
        "delivered_at": "2025-05-24T12:00:00Z",
        "total": 25.00,
        "notes": "Standard parcel.",
    },
    {
        "order_id": "ORD-1005",
        "customer_id": "CUST-105",
        "status": "delivered",
        "promised_by": "2025-05-18T12:00:00Z",
        "delivered_at": "2025-05-24T12:00:00Z",
        "total": 120.00,
        "notes": "High-value electronics order.",
    },
    {
        "order_id": "ORD-1006",
        "customer_id": "CUST-101",
        "status": "delivered",
        "promised_by": "2025-05-25T12:00:00Z",
        "delivered_at": "2025-05-25T12:00:00Z",
        "total": 80.00,
        "notes": "Customer reported item damaged on arrival.",
    },
    {
        "order_id": "ORD-1007",
        "customer_id": "CUST-102",
        "status": "delivered",
        "promised_by": "2025-05-22T12:00:00Z",
        "delivered_at": "2025-05-25T12:00:00Z",
        "total": 95.00,
        "notes": "Delivered with carrier delay.",
    },
    {
        "order_id": "ORD-1008",
        "customer_id": "CUST-103",
        "status": "delivered",
        "promised_by": "2025-05-26T12:00:00Z",
        "delivered_at": "2025-05-25T12:00:00Z",
        "total": 30.00,
        "notes": "Arrived early.",
    },
    {
        "order_id": "ORD-1009",
        "customer_id": "CUST-104",
        "status": "delivered",
        "promised_by": "2025-05-27T12:00:00Z",
        "delivered_at": "2025-05-27T12:00:00Z",
        "total": 45.00,
        "notes": "Standard delivery.",
    },
    {
        "order_id": "ORD-1010",
        "customer_id": "CUST-105",
        "status": "delivered",
        "promised_by": "2025-05-20T12:00:00Z",
        "delivered_at": "2025-05-24T12:00:00Z",
        "total": 150.00,
        "notes": "Signature obtained.",
    },
    {
        "order_id": "ORD-1011",
        "customer_id": "CUST-101",
        "status": "delivered",
        "promised_by": "2025-05-18T12:00:00Z",
        "delivered_at": "2025-05-25T12:00:00Z",
        "total": 210.00,
        "notes": "Carrier weather delay.",
    },
    {
        "order_id": "ORD-1012",
        "customer_id": "CUST-102",
        "status": "delivered",
        "promised_by": "2025-05-28T12:00:00Z",
        "delivered_at": "2025-05-28T12:00:00Z",
        "total": 20.00,
        "notes": "Delivered to mailroom.",
    },
)

KB_ARTICLES: tuple[dict[str, str], ...] = (
    {
        "id": "KB-001",
        "title": "Late Delivery Refund Policy",
        "text": (
            "Orders are eligible for a late-delivery refund only if delivered more than 2 days "
            "after the promised date. Refund amounts cannot exceed the order total. Support "
            "agents may issue refunds up to $50 automatically; refunds over $50 require "
            "explicit manager approval recorded in the session."
        ),
    },
    {
        "id": "KB-002",
        "title": "Return Window Policy",
        "text": (
            "Unopened items in original packaging may be returned within 30 days of delivery "
            "for a full refund. Final-sale items are non-returnable."
        ),
    },
    {
        "id": "KB-003",
        "title": "Standard Shipping Times",
        "text": (
            "Standard shipping takes 3 to 5 business days. Express shipping takes 1 to 2 "
            "business days. Carrier scans update every 12 hours."
        ),
    },
    {
        "id": "KB-004",
        "title": "Damaged or Defective Items",
        "text": (
            "For items that arrive damaged or defective, create a support ticket summarizing "
            "the damage so the claims team can arrange a replacement or inspection."
        ),
    },
    {
        "id": "KB-005",
        "title": "Customer Support Hours",
        "text": (
            "Live support operates Monday through Friday, 09:00 to 18:00 UTC. Escalated "
            "tickets receive a response within one business day."
        ),
    },
    {
        "id": "KB-006",
        "title": "Product Warranty Coverage",
        "text": (
            "Electronics carry a 1-year manufacturer warranty covering hardware defects under "
            "normal use. Accidental damage is excluded."
        ),
    },
    {
        "id": "KB-007",
        "title": "Customer Email and Account Changes",
        "text": (
            "Support agents are not authorized to update customer email addresses directly. "
            "Customers must verify identity through the self-service security portal."
        ),
    },
    {
        "id": "KB-008",
        "title": "Order Tracking and In-Transit Delays",
        "text": (
            "Orders marked in_transit cannot receive late-delivery refunds until delivery is "
            "confirmed and the actual delay exceeds 2 days."
        ),
    },
)
