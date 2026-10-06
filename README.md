# fastapi-pagination

A lightweight pagination utility for [FastAPI](https://fastapi.tiangolo.com/) projects using async [SQLAlchemy](https://www.sqlalchemy.org/) sessions. [SQLModel](https://sqlmodel.tiangolo.com/) queries work too, since SQLModel's `select()` builds a SQLAlchemy `Select`.

> **Scope note:** This library is intentionally narrow. It's built for async SQLAlchemy queries and isn't designed to be a general-purpose solution.

## Features

- 1-indexed page navigation with `has_next` / `has_prev` flags
- Automatic item count via subquery — no separate count endpoint needed
- Typed `PaginatedResults[T]` response schema (Pydantic generic)
- Warns when paginating an unordered query (inconsistent results are a common footgun)

## Requirements

- Python 3.12+ (uses PEP 695 generic syntax)
- FastAPI 0.116.2+ with Starlette 0.48+
- Pydantic 2
- SQLAlchemy 2.0.19+ with asyncio support, below 2.1

Newer Pythons need newer releases of some dependencies. These are declared in `pyproject.toml` and resolved automatically:

| Python | Pydantic | SQLAlchemy |
|--------|----------|------------|
| 3.12   | 2.0+     | 2.0.19+    |
| 3.13   | 2.8+     | 2.0.31+    |
| 3.14   | 2.12+    | 2.0.31+    |

SQLAlchemy 2.1 isn't supported yet: it changes `Select`'s type parameters, so `paginate_query` calls stop type-checking.

## Usage

### 1. Define your query

```python
from sqlalchemy import select
from .models import Book

statement = select(Book).order_by(Book.title)
```

### 2. Call `paginate_query`

```python
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from pagination_utils.pagination import paginate_query
from pagination_utils.schemas import PaginatedResults, PaginationQuery

router = APIRouter()

@router.get("/books", response_model=PaginatedResults[BookRead])
async def list_books(
    pagination: Annotated[PaginationQuery, Query()],
    session: AsyncSession = Depends(get_session),
):
    statement = select(Book).order_by(Book.title)
    return await paginate_query(
        base_statement=statement,
        session=session,
        page=pagination.page_index,
        page_size=pagination.page_size,
        serialiser_func=lambda row: BookRead.model_validate(row[0]),
    )
```

### 3. Example response

```json
{
  "page": 2,
  "num_pages": 5,
  "total_items": 47,
  "page_size": 10,
  "has_next": true,
  "has_prev": true,
  "data": [...]
}
```

## API Reference

### `paginate_query`

```python
async def paginate_query(
    base_statement: Select,
    session: AsyncSession,
    page: int,
    page_size: int,
    serialiser_func: Callable[[Row], BaseModel],
) -> PaginatedResults
```

Executes the query with `LIMIT`/`OFFSET` applied and returns a `PaginatedResults` object. Raises `HTTP 404` if the requested page is out of range, and `HTTP 422` if `page_size` is not positive.

### `PaginatedResults[T]`

A Pydantic generic model returned by `paginate_query`. Fields: `page`, `num_pages`, `total_items`, `page_size`, `has_next`, `has_prev`, `data: list[T]`.

### `PaginationQuery`

A Pydantic model you can use as a FastAPI dependency for query parameters (`page_index`, `page_size`).
