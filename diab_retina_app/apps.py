import os
import threading

from django.apps import AppConfig


class DiabRetinaAppConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'diab_retina_app'

    def ready(self):
        # `runserver` starts a child process (RUN_MAIN=true) that serves the site.
        # Load the model there in the background so the first click is not slow.
        if os.environ.get('RUN_MAIN') == 'true':
            from . import process
            threading.Thread(target=process.get_model, daemon=True).start()
