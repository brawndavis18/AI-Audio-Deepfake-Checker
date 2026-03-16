
from django.db import models

class Sample(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    file = models.FileField(upload_to='samples/')
    is_video = models.BooleanField(default=False)
    probability_ai = models.FloatField(null=True, blank=True)
    label = models.CharField(max_length=16, null=True, blank=True)  # 'AI' or 'Human'
    notes = models.TextField(blank=True, default='')

    def __str__(self):
        return f"Sample #{self.pk} ({'video' if self.is_video else 'audio'})"
