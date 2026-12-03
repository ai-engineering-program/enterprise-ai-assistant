from fastapi import FastAPI

from app.api.routes import router as api_router

app = FastAPI(title="Enterprise AI Assistant", version="0.1.0")
app.include_router(api_router)


@app.get("/health")
async def health():
    """Health check endpoint — always returns 200 OK."""
    return {"status": "ok", "version": "0.1.0"}


# TODO (c11 lesson 1.3): подключить composition root (app/production/assembly.py) - строго аддитивно.
#   1. Импортируйте assembly_from_env и install_assembly из app.production.assembly.
#   2. Сразу после app.include_router(...) соберите систему: assembly = assembly_from_env().
#      Переменная окружения ASSEMBLY_PROFILE не задана - assembly_from_env() вернёт None, и приложение должно
#      работать ровно как раньше (существующие тесты не должны заметить изменений).
#   3. Если assembly не None - вызовите install_assembly(app, assembly): сборка попадёт в app.state.assembly,
#      а GET /system/config покажет профиль, версию конфигурации, включённые слои и флаги.
#   4. Конфигурацию слои сами не читают: все настройки приходят из сборки, а не из os.environ внутри app/api.
