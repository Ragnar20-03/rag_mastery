"""
api.py — HTTP API request handlers

Each function handles one API endpoint.
All endpoints require a valid JWT token in the Authorization header,
except /login which issues the token.
"""

from auth import verify_token, login, require_role
from models import User, Product, Order


# ── In-memory stores (replace with DB in production) ─────────────────────────
_users: dict[str, dict] = {}
_products: dict[int, Product] = {}
_orders: dict[int, Order] = {}
_token_blacklist: set = set()


def _get_current_user(token: str) -> dict | None:
    """Extract and validate user from Authorization token."""
    if token in _token_blacklist:
        return None
    return verify_token(token)


def handle_login(body: dict) -> dict:
    """
    POST /login
    Body: { "username": str, "password": str }
    Returns: { "token": str } or { "error": str }
    """
    username = body.get("username", "")
    password = body.get("password", "")

    if not username or not password:
        return {"error": "Username and password are required", "status": 400}

    token = login(username, password, _users)
    if not token:
        return {"error": "Invalid credentials", "status": 401}

    return {"token": token, "status": 200}


def handle_get_profile(token: str) -> dict:
    """
    GET /profile
    Returns the current user's profile.
    Requires valid JWT token.
    """
    user_data = _get_current_user(token)
    if not user_data:
        return {"error": "Unauthorized", "status": 401}

    username = next((u for u, d in _users.items() if d["id"] == user_data["user_id"]), None)
    if not username:
        return {"error": "User not found", "status": 404}

    user_info = _users[username].copy()
    user_info.pop("password_hash", None)   # never expose password hash
    return {"user": user_info, "status": 200}


def handle_list_products(token: str, category: str = None) -> dict:
    """
    GET /products?category=<optional>
    Returns all products, optionally filtered by category.
    Requires valid JWT token.
    """
    if not _get_current_user(token):
        return {"error": "Unauthorized", "status": 401}

    products = list(_products.values())
    if category:
        products = [p for p in products if p.category == category]

    return {
        "products": [{"id": p.id, "name": p.name, "price": p.price,
                      "available": p.is_available()} for p in products],
        "status": 200,
    }


def handle_create_order(token: str, body: dict) -> dict:
    """
    POST /orders
    Body: { "items": [{"product_id": int, "quantity": int}] }
    Creates a new order for the current user.
    """
    user_data = _get_current_user(token)
    if not user_data:
        return {"error": "Unauthorized", "status": 401}

    items = body.get("items", [])
    if not items:
        return {"error": "Order must contain at least one item", "status": 400}

    order_id = len(_orders) + 1
    order = Order(id=order_id, user_id=user_data["user_id"])

    for item in items:
        product = _products.get(item["product_id"])
        if not product:
            return {"error": f"Product {item['product_id']} not found", "status": 404}
        if not product.is_available():
            return {"error": f"Product {product.name} is out of stock", "status": 400}
        try:
            order.add_item(product, item["quantity"])
        except ValueError as e:
            return {"error": str(e), "status": 400}

    _orders[order_id] = order
    return {"order_id": order_id, "total": order.total(), "status": 201}


def handle_cancel_order(token: str, order_id: int) -> dict:
    """
    DELETE /orders/<order_id>
    Cancel an existing order. User can only cancel their own orders.
    Admins can cancel any order.
    """
    user_data = _get_current_user(token)
    if not user_data:
        return {"error": "Unauthorized", "status": 401}

    order = _orders.get(order_id)
    if not order:
        return {"error": "Order not found", "status": 404}

    is_admin = user_data.get("role") == "admin"
    if order.user_id != user_data["user_id"] and not is_admin:
        return {"error": "Forbidden", "status": 403}

    try:
        order.cancel()
    except ValueError as e:
        return {"error": str(e), "status": 400}

    return {"message": "Order cancelled", "status": 200}


def handle_admin_list_users(token: str) -> dict:
    """
    GET /admin/users
    Admin-only endpoint. Returns all users in the system.
    Requires admin role.
    """
    if not require_role(token, "admin"):
        return {"error": "Forbidden — admin access required", "status": 403}

    safe_users = [
        {k: v for k, v in u.items() if k != "password_hash"}
        for u in _users.values()
    ]
    return {"users": safe_users, "status": 200}
