import sqlite3
from src.utils import normalize_title


class DocDB(object):
    """Sqlite backed document storage.

    Implements get_doc_text(doc_id).
    """

    def __init__(self, db_path):
        self.path = db_path
        self.connection = sqlite3.connect(self.path, check_same_thread=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        """Close the connection to the database."""
        self.connection.close()

    def get_doc_ids(self):
        """Fetch all ids of docs stored in the db."""
        cursor = self.connection.cursor()
        cursor.execute("SELECT id FROM documents")
        results = [r[0] for r in cursor.fetchall()]
        cursor.close()
        return results

    def get_doc_info(self, doc_id):
        if not doc_id.endswith('_0'):
            doc_id += '_0'
        cursor = self.connection.cursor()
        cursor.execute(
            "SELECT * FROM documents WHERE id = ?",
            (normalize_title(doc_id),)
        )
        result = cursor.fetchall()
        cursor.close()
        return result if result is None else result[0]

