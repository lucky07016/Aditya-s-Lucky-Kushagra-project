from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name='Prediction',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('image', models.FileField(blank=True, upload_to='uploads/%Y/%m/')),
                ('sample_name', models.CharField(blank=True, max_length=120)),
                ('source', models.CharField(choices=[('upload', 'Uploaded'), ('sample', 'Sample')], default='upload', max_length=10)),
                ('label_index', models.PositiveSmallIntegerField()),
                ('label', models.CharField(max_length=30)),
                ('confidence', models.FloatField(help_text='Probability of the predicted stage, 0-100')),
                ('probabilities', models.JSONField(help_text='Probability of each of the 5 stages, 0-100')),
                ('looks_like_fundus', models.BooleanField(default=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
            ],
            options={
                'ordering': ['-created_at'],
            },
        ),
    ]
