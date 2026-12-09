from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path

from diab_retina_app import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.index, name='index'),
    path('api/predict/', views.predict, name='predict'),
    path('history/', views.history, name='history'),
    path('about/', views.about, name='about'),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
