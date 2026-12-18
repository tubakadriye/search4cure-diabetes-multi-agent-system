import asyncio
import uuid

from google.adk.sessions import DatabaseSessionService


def test_database_agent_session_survives_service_restart(tmp_path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'adk_sessions.db'}"
    app_name = "session-persistence-test"
    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())

    async def run():
        first_service = DatabaseSessionService(db_url=db_url)
        await first_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            state={"persistence_probe": "survived-restart"},
        )
        await first_service.close()

        after_restart = DatabaseSessionService(db_url=db_url)
        restored = await after_restart.get_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
        )
        assert restored is not None
        assert restored.state["persistence_probe"] == "survived-restart"
        await after_restart.delete_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
        )
        await after_restart.close()

    asyncio.run(run())