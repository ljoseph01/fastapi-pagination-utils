"""Static typing checks for paginate_query, run through mypy by test_typing.py.

Nothing here is executed. assert_type() calls fail mypy if an inferred type
changes, and each `# type: ignore[...]` marks a call that must stay a type
error: with warn_unused_ignores, mypy fails if the error goes away.
"""
from typing import assert_type

from pagination_utils.pagination import paginate_query
from pagination_utils.schemas import PaginatedResults
from pydantic import BaseModel
from sqlalchemy import Row, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Book(Base):
    __tablename__ = "typing_books"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str]


class BookRead(BaseModel):
    id: int
    title: str


class NotAModel:
    pass


def serialise_book(row: tuple[Book]) -> BookRead:
    return BookRead(id=row[0].id, title=row[0].title)


async def entity_select(session: AsyncSession) -> None:
    result = await paginate_query(
        select(Book).order_by(Book.id), session, 1, 10, serialise_book
    )
    assert_type(result, PaginatedResults[BookRead])
    assert_type(result.data, list[BookRead])


async def entity_select_lambda(session: AsyncSession) -> None:
    # The serialiser's row type is inferred from the statement.
    await paginate_query(
        select(Book).order_by(Book.id), session, 1, 10,
        lambda row: BookRead.model_validate(assert_type(row, tuple[Book])[0]),
    )


async def column_select(session: AsyncSession) -> None:
    def serialise(row: tuple[int, str]) -> BookRead:
        book_id, title = row
        return BookRead(id=book_id, title=title)

    result = await paginate_query(
        select(Book.id, Book.title).order_by(Book.id), session, 1, 10, serialise
    )
    assert_type(result, PaginatedResults[BookRead])


async def serialiser_receives_tuple_not_row(session: AsyncSession) -> None:
    # Rows are converted with Row._tuple(), so a Row-typed serialiser is wrong.
    def serialise(row: Row[tuple[Book]]) -> BookRead:
        return serialise_book(row._tuple())

    await paginate_query(
        select(Book), session, 1, 10, serialise  # type: ignore[arg-type]
    )


async def serialiser_row_type_mismatch(session: AsyncSession) -> None:
    def serialise(row: tuple[int, str]) -> BookRead:
        return BookRead(id=row[0], title=row[1])

    await paginate_query(
        select(Book), session, 1, 10, serialise  # type: ignore[arg-type]
    )


async def serialiser_must_return_model(session: AsyncSession) -> None:
    def serialise(row: tuple[Book]) -> NotAModel:
        return NotAModel()

    await paginate_query(  # type: ignore[type-var]
        select(Book), session, 1, 10, serialise
    )
