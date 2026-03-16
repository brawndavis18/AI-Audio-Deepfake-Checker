
from rest_framework import serializers
from .models import Sample

class SampleSerializer(serializers.ModelSerializer):
    class Meta:
        model = Sample
        fields = ['id', 'created_at', 'file', 'is_video', 'probability_ai', 'label', 'notes']
        read_only_fields = ['id', 'created_at', 'probability_ai', 'label']
