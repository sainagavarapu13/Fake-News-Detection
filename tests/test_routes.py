import base64
import re
import unittest
import zlib
from unittest.mock import patch

from app import app


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_route(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)

    def test_check_route(self):
        response = self.client.get('/check')
        self.assertEqual(response.status_code, 200)

    def test_health_route(self):
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)

    def test_api_prediction_empty(self):
        response = self.client.post('/api/predict', json={'news': ''})
        self.assertEqual(response.status_code, 400)
        self.assertIn('Please enter a news article', response.get_json()['error'])

    @patch('app.predict_news')
    def test_api_prediction_rejects_short_article(self, predict_mock):
        response = self.client.post('/api/predict', json={
            'news': 'The health department reported strong progress on its vaccination program today.'
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn('at least 50 words', response.get_json()['error'])
        predict_mock.assert_not_called()

    @patch('app.save_prediction')
    def test_api_prediction_valid(self, save_mock):
        payload = {
            'news': 'Government officials announced a new infrastructure program for the city and local workers after the election results were verified by the committee. '
                    'The agency published the full report, implementation timeline, budget details, and expected outcomes for the regional projects. '
                    'Independent reviewers will monitor progress, publish updates, and report whether the program meets its stated goals.',
            'source': {'title': 'Regional infrastructure program announced'},
        }
        response = self.client.post('/api/predict', json=payload)
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertTrue(result['success'])
        self.assertIn('word_count', result['nlp_analysis'])
        self.assertIn('sentiment_percentages', result['nlp_analysis'])
        self.assertTrue(all(isinstance(keyword, str) for keyword in result['keywords']))
        self.assertEqual(set(result['entities']), {'people', 'organizations', 'locations', 'dates'})
        self.assertIn('positive_features', result['explainability'])
        self.assertEqual(result['source']['title'], payload['source']['title'])
        save_mock.assert_called_once()
        self.assertIsNone(save_mock.call_args.kwargs['user_id'])
        self.assertEqual(save_mock.call_args.kwargs['nlp_analysis'], result['nlp_analysis'])
        self.assertEqual(save_mock.call_args.kwargs['entities'], result['entities'])

    @patch('app.save_prediction')
    @patch('app.predict_news')
    def test_api_prediction_saves_authenticated_owner(self, predict_mock, save_mock):
        predict_mock.return_value = {
            'prediction': 'REAL',
            'label': 1,
            'fake_probability': 0.1,
            'real_probability': 0.9,
            'confidence': 90.0,
            'model_name': 'test-model',
        }
        with self.client.session_transaction() as session:
            session['user'] = {'id': 42, 'name': 'Test User', 'email': 'test@example.test'}

        response = self.client.post('/api/predict', json={
            'news': 'This article contains enough words to pass validation and test account-specific history storage. '
                    'The complete report explains the background, describes the methods, quotes the responsible offices, and provides supporting details. '
                    'Researchers also documented the timeline, independent review process, public comments, and expected outcomes. '
                    'The review will continue throughout the year, and findings will be made available through official public records for everyone to examine.'
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(save_mock.call_args.kwargs['user_id'], 42)

    @patch('app.get_history', return_value=[])
    def test_history_page_queries_authenticated_owner(self, history_mock):
        with self.client.session_transaction() as session:
            session['user'] = {'id': 42, 'name': 'Test User', 'email': 'test@example.test'}

        response = self.client.get('/history')
        self.assertEqual(response.status_code, 200)
        history_mock.assert_called_once_with(limit=30, user_id=42)

    def test_dashboard_and_profile_query_authenticated_analytics(self):
        dashboard_data = {
            'application_stats': {
                'total_predictions': 0,
                'real_predictions': 0,
                'fake_predictions': 0,
                'average_confidence': 0,
            },
            'metrics': {'results': [], 'best_model': None},
            'prediction_distribution': {'REAL': 0, 'FAKE': 0},
        }
        with self.client.session_transaction() as session:
            session['user'] = {'id': 42, 'name': 'Test User', 'email': 'test@example.test'}
        with patch('app.get_dashboard_data', return_value=dashboard_data) as stats_mock, patch('app.get_history', return_value=[]) as history_mock:
            dashboard_response = self.client.get('/dashboard')
            self.assertEqual(dashboard_response.status_code, 200)
            dashboard_html = dashboard_response.get_data(as_text=True)
            self.assertNotIn('href="/modules"', dashboard_html)
            self.assertNotIn('Welcome to your dashboard', dashboard_html)
            for chart_id in ('predictionChart', 'predictionTrendChart', 'confidenceChart', 'keywordChart', 'featureImportanceChart', 'modelChart'):
                self.assertIn(f'id="{chart_id}"', dashboard_html)
            self.assertIn('Confusion matrix', dashboard_html)
            self.assertIn('Recent predictions', dashboard_html)
            self.assertEqual(stats_mock.call_args.kwargs['user_id'], 42)
            self.assertEqual(history_mock.call_args.kwargs['user_id'], 42)
            profile_response = self.client.get('/profile')
            self.assertEqual(profile_response.status_code, 200)
            self.assertIn('id="profile-photo-input"', profile_response.get_data(as_text=True))
            self.assertEqual(stats_mock.call_args.kwargs['user_id'], 42)

    @patch('app.save_prediction')
    @patch('app.predict_news')
    def test_api_prediction_can_skip_history(self, predict_mock, save_mock):
        predict_mock.return_value = {
            'prediction': 'REAL',
            'label': 1,
            'fake_probability': 0.1,
            'real_probability': 0.9,
            'confidence': 90.0,
            'model_name': 'test-model',
        }
        response = self.client.post('/api/predict', json={
            'news': 'This article contains enough words to satisfy the normal prediction input length requirements. '
                    'It also includes a detailed account, named sources, background information, and supporting facts for a complete model evaluation. '
                    'The full report provides methods, dates, expert comments, and details about the findings. '
                    'The review will continue throughout the year, and findings will be made available through official public records for everyone to examine.',
            'save_history': False,
        })
        self.assertEqual(response.status_code, 200)
        save_mock.assert_not_called()

    @patch('app.predict_news')
    def test_api_prediction_rejects_unsupported_language_with_analysis(self, predict_mock):
        article = (
            "El gobierno anunció un nuevo programa para apoyar a las comunidades locales y mejorar los servicios públicos. "
            "Las autoridades publicaron un informe detallado con fechas, presupuesto, objetivos y resultados esperados. "
            "Los investigadores independientes revisarán los datos y compartirán sus conclusiones con los ciudadanos. "
            "El proyecto comenzará el próximo mes y continuará durante todo el año."
        )
        response = self.client.post('/api/predict', json={'news': article})
        self.assertEqual(response.status_code, 422)
        self.assertIn('nlp_analysis', response.get_json())
        predict_mock.assert_not_called()

    def test_analysis_apis_reject_non_text_json_values(self):
        analyze_response = self.client.post('/api/analyze-text', json={'news': ['not', 'text']})
        summarize_response = self.client.post('/api/summarize', json={'news': {'article': 'not text'}})
        predict_response = self.client.post('/api/predict', json={'news': ['not', 'text']})
        self.assertEqual(analyze_response.status_code, 400)
        self.assertEqual(summarize_response.status_code, 400)
        self.assertEqual(predict_response.status_code, 400)

    @patch('app.fetch_article_details', return_value={
        'text': 'An article with more than fifty characters is returned to the detector.',
        'url': 'https://news.example/article',
        'metadata': {'site_name': 'news.example', 'author': 'Reporter'},
    })
    def test_extract_url_route_returns_article_text_and_source(self, fetch_mock):
        response = self.client.post('/api/extract-url', json={'url': 'https://news.example/article'})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()['success'])
        self.assertIn('returned to the detector', response.get_json()['news'])
        self.assertEqual(response.get_json()['source']['author'], 'Reporter')
        fetch_mock.assert_called_once_with('https://news.example/article')

    def test_modules_and_model_comparison_pages_render(self):
        modules = self.client.get('/modules')
        models = self.client.get('/models')
        self.assertEqual(modules.status_code, 200)
        self.assertEqual(modules.get_data(as_text=True).count('module-card'), 16)
        self.assertEqual(models.status_code, 200)
        self.assertIn('Accuracy', models.get_data(as_text=True))

    @patch('app.get_dataset_summary', return_value={
        'file_name': 'train.csv', 'record_count': 3, 'size_mb': 0.1,
        'missing_total': 0, 'duplicate_content': 1, 'missing_by_column': {'title': 0},
        'label_distribution': {'0': 2, '1': 1}, 'valid_labels': True,
    })
    def test_dataset_page_renders_dataset_quality(self, summary_mock):
        response = self.client.get('/dataset')
        self.assertEqual(response.status_code, 200)
        self.assertIn('Class distribution', response.get_data(as_text=True))
        summary_mock.assert_called_once_with()

    @patch('app.analyze_text', return_value={
        'language': 'English', 'language_code': 'en', 'supported_for_prediction': True,
        'word_count': 6, 'keywords': [], 'entities': [],
    })
    def test_text_analysis_api_returns_analysis(self, analyze_mock):
        response = self.client.post('/api/analyze-text', json={'news': 'An article with enough words to analyze.'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['language_code'], 'en')
        analyze_mock.assert_called_once()

    @patch('app.summarize_article', return_value={'summary': 'A concise summary.', 'sentences': 1})
    def test_summarize_api_returns_summary(self, summarize_mock):
        response = self.client.post('/api/summarize', json={'news': 'An article with enough words to summarize.'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['summary'], 'A concise summary.')
        summarize_mock.assert_called_once()

    def test_pdf_report_endpoint_returns_pdf(self):
        article = 'A sample article includes a verifiable title, useful analysis, and the full source text.'
        response = self.client.post('/api/report.pdf', json={
            'news': article,
            'prediction': 'REAL', 'confidence': 91.2, 'model_name': 'Linear SVM',
            'source': {'title': 'Report title'},
            'analysis': {
                'language': 'English', 'word_count': 15, 'sentence_count': 1,
                'character_count': len(article), 'paragraph_count': 1,
                'average_sentence_length': 15, 'readability_score': 61.2,
                'sentiment': 'Neutral',
                'sentiment_percentages': {'positive': 0, 'neutral': 100, 'negative': 0},
                'keywords': [{'word': 'verifiable', 'score': 0.42}],
                'entities': {'people': [], 'organizations': [], 'locations': [], 'dates': []},
            },
            'keywords': ['verifiable'],
            'entities': {'people': [], 'organizations': [], 'locations': [], 'dates': []},
            'explainability': {'important_features': [{'term': 'source', 'direction': 'Positive', 'score': 0.12}]},
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'application/pdf')
        self.assertTrue(response.data.startswith(b'%PDF'))
        streams = re.findall(rb'stream\r?\n(.*?)\r?\nendstream', response.data, re.DOTALL)
        streams = re.findall(rb'stream\r?\n(.*?)endstream', response.data, re.DOTALL)
        page_text = b''.join(
            zlib.decompress(base64.a85decode(stream.strip().removesuffix(b'~>')))
            for stream in streams
        )
        self.assertIn(b'FACTCHECK AI', page_text)
        self.assertIn(b'Report title', page_text)
        self.assertIn(b'verifiable', page_text)
        self.assertIn(article.encode(), page_text)


if __name__ == '__main__':
    unittest.main()
