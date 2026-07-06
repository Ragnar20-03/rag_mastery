"""
models.py — Data models for the application
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class User:
    """Represents a registered user in the system."""
    id: int
    username: str
    email: str
    password_hash: str
    role: str = "user"              # "user" | "admin" | "moderator"
    is_active: bool = True
    created_at: datetime = field(default_factory=datetime.now)

    def is_admin(self) -> bool:
        return self.role == "admin"

    def deactivate(self):
        """Soft-delete: mark user as inactive instead of deleting."""
        self.is_active = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "role": self.role,
            "is_active": self.is_active,
        }


@dataclass
class Product:
    """Represents a product in the catalog."""
    id: int
    name: str
    price: float
    stock: int
    category: str
    description: str = ""

    def is_available(self) -> bool:
        return self.stock > 0

    def apply_discount(self, percent: float) -> float:
        """Return the discounted price (does not modify the product)."""
        if not 0 < percent < 100:
            raise ValueError("Discount must be between 0 and 100 percent")
        return round(self.price * (1 - percent / 100), 2)

    def reduce_stock(self, quantity: int):
        """Reduce stock after a purchase. Raises if insufficient."""
        if quantity > self.stock:
            raise ValueError(f"Insufficient stock. Available: {self.stock}, Requested: {quantity}")
        self.stock -= quantity


@dataclass
class OrderItem:
    """A single line item in an order."""
    product_id: int
    quantity: int
    unit_price: float

    def subtotal(self) -> float:
        return round(self.quantity * self.unit_price, 2)


@dataclass
class Order:
    """Represents a customer order."""
    id: int
    user_id: int
    items: list[OrderItem] = field(default_factory=list)
    status: str = "pending"         # pending | confirmed | shipped | delivered | cancelled
    created_at: datetime = field(default_factory=datetime.now)

    def total(self) -> float:
        return round(sum(item.subtotal() for item in self.items), 2)

    def add_item(self, product: Product, quantity: int):
        """Add a product to the order and reduce its stock."""
        product.reduce_stock(quantity)
        self.items.append(OrderItem(product.id, quantity, product.price))

    def cancel(self):
        """Cancel the order if it hasn't shipped yet."""
        if self.status in ("shipped", "delivered"):
            raise ValueError("Cannot cancel an order that has already shipped.")
        self.status = "cancelled"

    def confirm(self):
        if self.status != "pending":
            raise ValueError("Only pending orders can be confirmed.")
        self.status = "confirmed"
