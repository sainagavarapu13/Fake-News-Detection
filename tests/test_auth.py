import tempfile
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app


class TestAuthenticationRoutes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        database_path = Path(self.temp_dir.name) / "users.sqlite3"
        patcher = patch("database.auth.DATABASE_PATH", database_path)
        patcher.start()
        self.addCleanup(patcher.stop)
        stats_patcher = patch("app.get_dashboard_data", return_value={"application_stats": {
            "total_predictions": 0,
            "real_predictions": 0,
            "fake_predictions": 0,
        }})
        stats_patcher.start()
        self.addCleanup(stats_patcher.stop)
        self.client = app.test_client()

    def _csrf_token(self, route):
        response = self.client.get(route)
        self.assertEqual(response.status_code, 200)
        with self.client.session_transaction() as flask_session:
            return flask_session["csrf_token"]

    def _current_csrf_token(self):
        with self.client.session_transaction() as flask_session:
            return flask_session["csrf_token"]

    def test_signup_login_and_logout(self):
        token = self._csrf_token("/signup")
        response = self.client.post("/signup", data={
            "csrf_token": token,
            "name": "Test User",
            "email": "test@example.com",
            "password": "a-strong-test-password",
            "confirm_password": "a-strong-test-password",
        })
        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as flask_session:
            self.assertEqual(flask_session["user"]["email"], "test@example.com")

        token = self._csrf_token("/profile")
        response = self.client.post("/logout", data={"csrf_token": token})
        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as flask_session:
            self.assertNotIn("user", flask_session)

        token = self._csrf_token("/login")
        response = self.client.post("/login", data={
            "csrf_token": token,
            "email": "TEST@example.com",
            "password": "a-strong-test-password",
            "next": "//example.com/redirect",
        })
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith("/profile"))
        with self.client.session_transaction() as flask_session:
            self.assertEqual(flask_session["user"]["name"], "Test User")

    def test_duplicate_email_is_rejected(self):
        for _ in range(2):
            token = self._csrf_token("/signup")
            response = self.client.post("/signup", data={
                "csrf_token": token,
                "name": "Test User",
                "email": "same@example.com",
                "password": "a-strong-test-password",
                "confirm_password": "a-strong-test-password",
            })
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"already exists", response.data)

    def test_password_is_hashed_and_bad_password_is_rejected(self):
        token = self._csrf_token("/signup")
        self.client.post("/signup", data={
            "csrf_token": token,
            "name": "Test User",
            "email": "hash@example.com",
            "password": "a-strong-test-password",
            "confirm_password": "a-strong-test-password",
        })
        database_path = Path(self.temp_dir.name) / "users.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            stored_hash = connection.execute("SELECT password_hash FROM users WHERE email = ?", ("hash@example.com",)).fetchone()[0]
        finally:
            connection.close()
        self.assertNotEqual(stored_hash, "a-strong-test-password")
        self.client.post("/logout", data={"csrf_token": self._csrf_token("/profile")})
        token = self._csrf_token("/login")
        response = self.client.post("/login", data={
            "csrf_token": token,
            "email": "hash@example.com",
            "password": "incorrect-password",
        })
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Email or password is incorrect", response.data)

    def test_profile_requires_login(self):
        response = self.client.get("/profile")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login?next=/profile", response.headers["Location"])

    def test_auth_forms_reject_missing_csrf(self):
        response = self.client.post("/login", data={"email": "test@example.com", "password": "wrong"})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()