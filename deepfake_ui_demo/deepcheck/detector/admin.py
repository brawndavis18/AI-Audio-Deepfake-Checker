
from django.contrib import admin
from .models import Sample

@admin.register(Sample)
class SampleAdmin(admin.ModelAdmin):
    list_display = ('id', 'created_at', 'is_video', 'probability_ai', 'label')
    readonly_fields = ('created_at', 'probability_ai', 'label')
