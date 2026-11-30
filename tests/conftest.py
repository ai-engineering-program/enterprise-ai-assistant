def pytest_configure(config):
    for line in (
        "unit: тесты без внешних сервисов",
        "integration: тесты, которым нужны запущенные сервисы",
        "smoke: быстрый eval-уровень для каждого PR",
        "full: полный eval-уровень перед релизом",
    ):
        config.addinivalue_line("markers", line)
