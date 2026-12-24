"""WSGI entry point for the public Reserving Studio showcase."""

from source.dashboard_frontend import create_showcase_app

app = create_showcase_app().server


if __name__ == "__main__":
    create_showcase_app().run(host="127.0.0.1", port=8050, debug=False)
