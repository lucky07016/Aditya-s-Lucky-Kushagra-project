from django.db import models


class Prediction(models.Model):
    """One screening result, kept so it can be shown on the History page."""

    SOURCE_CHOICES = [('upload', 'Uploaded'), ('sample', 'Sample')]

    image = models.FileField(upload_to='uploads/%Y/%m/', blank=True)
    sample_name = models.CharField(max_length=120, blank=True)
    source = models.CharField(max_length=10, choices=SOURCE_CHOICES, default='upload')

    label_index = models.PositiveSmallIntegerField()
    label = models.CharField(max_length=30)
    confidence = models.FloatField(help_text='Probability of the predicted stage, 0-100')
    probabilities = models.JSONField(help_text='Probability of each of the 5 stages, 0-100')
    looks_like_fundus = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.label} ({self.confidence:.1f}%) - {self.created_at:%Y-%m-%d %H:%M}'

    @property
    def thumb_url(self):
        if self.image:
            return self.image.url
        if self.sample_name:
            return f'/static/samples/{self.sample_name}'
        return ''
