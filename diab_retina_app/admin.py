from django.contrib import admin

from .models import Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('created_at', 'label', 'confidence', 'source', 'looks_like_fundus')
    list_filter = ('label', 'source')
