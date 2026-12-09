import abc
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from clients.postgres_client import (
    close_postgres_connection,
    init_postgres_client,
    postgres_session,
)


class BaseSeeder(abc.ABC):
    """Abstract Base Seeder providing async database sessions and logging context."""

    @abc.abstractmethod
    async def seed(self, session: AsyncSession) -> None:
        """Execute seeding logic within an active session transaction."""
        pass

    async def run(self) -> None:
        """Run the seeder with session context and error handling."""
        seeder_name = self.__class__.__name__
        logger.info(f"Starting execution of seeder: {seeder_name}...")

        await init_postgres_client()
        try:
            session_factory = postgres_session()
            if session_factory is None:
                raise RuntimeError(
                    "PostgreSQL session factory is not initialized. Call init_postgres_client() first."
                )

            async with session_factory() as session:
                try:
                    await self.seed(session)
                    await session.commit()
                    logger.info(f"Successfully executed seeder: {seeder_name}.")
                except Exception as exc:
                    await session.rollback()
                    logger.error(f"Error executing seeder {seeder_name}: {exc}")
                    raise exc
        finally:
            await close_postgres_connection()
