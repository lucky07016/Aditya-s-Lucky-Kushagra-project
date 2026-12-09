from django.test import TestCase
from django.urls import reverse


class PageTests(TestCase):
    """Quick checks that do not need the model: run with `python manage.py test`."""

    def test_pages_load(self):
        for name in ('index', 'history', 'about'):
            self.assertEqual(self.client.get(reverse(name)).status_code, 200)

    def test_predict_requires_post(self):
        self.assertEqual(self.client.get(reverse('predict')).status_code, 405)

    def test_predict_without_image(self):
        r = self.client.post(reverse('predict'))
        self.assertEqual(r.status_code, 400)

    def test_predict_rejects_non_image(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        bad = SimpleUploadedFile('notes.jpg', b'this is not an image', content_type='image/jpeg')
        r = self.client.post(reverse('predict'), {'image': bad})
        self.assertEqual(r.status_code, 400)

    def test_predict_rejects_unknown_sample(self):
        r = self.client.post(reverse('predict'), {'sample': '../../settings.py'})
        self.assertEqual(r.status_code, 400)
